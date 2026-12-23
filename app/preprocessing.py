"""METAR preprocessing pipeline for API inference.

Replicates preparar_datos_lstm.py but uses pre-trained scalers (transform, not fit_transform)
and accepts either raw METAR strings or auto-fetches from SIMFAC API.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import urllib.request
import warnings
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

FEATURES_IN = ["dir_sin", "dir_cos", "intensidad_kt", "temperatura", "rocio"]
N_BACK = 20
SIMFAC_URL = "https://simfac.fac.mil.co/api/1.0/metaresForOacisForTimes"
_DEFAULT_LOOKBACK_HOURS = 30  # >N_BACK to have margin after cleaning
MAX_ANTIGUEDAD_HORAS = float(os.getenv("MAX_METAR_AGE_HOURS", "3"))
MAX_HORAS_IMPUTADAS = 4  # dentro de la ventana de N_BACK horas
RANGOS = {"temperatura": (-10, 35), "rocio": (-20, 25)}  # posibles en El Dorado


class FuenteNoDisponible(RuntimeError):
    """SIMFAC no responde o no entrega datos suficientes y recientes."""


# ---------------------------------------------------------------------------
# SIMFAC API
# ---------------------------------------------------------------------------

def _fetch_simfac(oaci: str, hours: int = _DEFAULT_LOOKBACK_HOURS) -> pd.DataFrame:
    now = datetime.now(timezone.utc)
    begin = int((now - timedelta(hours=hours)).timestamp())
    end = int(now.timestamp())
    url = f"{SIMFAC_URL}?beginDate={begin}&endDate={end}&oacis={oaci}"

    req = urllib.request.Request(url, method="GET")
    records = []
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for _, airports in data.items():
            for airport in airports:
                for entry in airport.get("METARES", []):
                    records.append({
                        "FECHA_HORA_REPORTE": entry.get("Date", ""),
                        "METAR": entry.get("METAR", ""),
                    })
    except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError) as exc:
        raise FuenteNoDisponible(f"SIMFAC no respondio con datos validos: {exc}") from exc

    df = pd.DataFrame(records, columns=["FECHA_HORA_REPORTE", "METAR"])
    if not df.empty:
        df["FECHA_HORA_REPORTE"] = pd.to_datetime(
            df["FECHA_HORA_REPORTE"], format="%d-%m-%Y %H:%M:%S", errors="coerce"
        )
    return df


# ---------------------------------------------------------------------------
# METAR string parsing
# ---------------------------------------------------------------------------

def _resolver_fecha(dia: int, hora: int, minuto: int, ahora: datetime) -> Optional[datetime]:
    """Fecha mas reciente que coincide con el grupo DDHHMMZ y no esta en el futuro.

    El METAR no trae mes: un dia 30 leido el dia 1 pertenece al mes anterior.
    """
    anio, mes = ahora.year, ahora.month
    for _ in range(3):  # ningun dia falta en dos meses seguidos
        try:
            fecha = datetime(anio, mes, dia, hora, minuto, tzinfo=timezone.utc)
            if fecha <= ahora + timedelta(hours=1):
                return fecha
        except ValueError:
            pass
        anio, mes = (anio - 1, 12) if mes == 1 else (anio, mes - 1)
    return None


def _parse_metar_strings(
    metar_list: list[str], oaci: str = "SKBO", ahora: Optional[datetime] = None
) -> pd.DataFrame:
    """Convert raw METAR strings to a DataFrame with FECHA_HORA_REPORTE and METAR columns."""
    ahora = ahora or datetime.now(timezone.utc)
    records = []
    for raw in metar_list:
        raw = re.sub(r"^(?:(?:METAR|SPECI|COR)\s+)+", "", raw.strip())
        tokens = raw.split()
        if len(tokens) < 3:
            continue
        match = re.match(r"^(\d{2})(\d{2})(\d{2})Z$", tokens[1])
        fecha = _resolver_fecha(*map(int, match.groups()), ahora) if match else None
        if fecha is None:
            continue
        if tokens[0] != oaci:
            raise ValueError(f"El modelo solo admite reportes de {oaci}; se recibio uno de {tokens[0][:10]}.")
        records.append({"FECHA_HORA_REPORTE": fecha, "METAR": raw})

    return pd.DataFrame(records, columns=["FECHA_HORA_REPORTE", "METAR"])


# ---------------------------------------------------------------------------
# Feature extraction (mirrors preparar_datos_lstm.py)
# ---------------------------------------------------------------------------

_VIENTO_RE = re.compile(r"^(\d{3}|VRB)(\d{2,3})(G\d{2,3})?KT$")


def _parse_viento(cadena: str) -> tuple[Optional[float], Optional[float], float]:
    if not cadena or not isinstance(cadena, str):
        return None, None, 0.0
    cadena = re.sub(r"[A-Za-z]{3}$", "KT", cadena)
    m = _VIENTO_RE.match(cadena)
    if not m:
        return None, None, 0.0
    direccion = float(m.group(1)) if m.group(1) != "VRB" else None
    velocidad = float(m.group(2))
    rafaga = float(m.group(3)[1:]) if m.group(3) else 0.0
    return direccion, velocidad, rafaga


def _buscar_temp_rocio(tokens: list[str]) -> tuple[Optional[float], Optional[float]]:
    patron = re.compile(r"^(M?)(\d{1,2})/(M?)(\d{1,2})=*$")
    for t in tokens:
        m = patron.match(t)
        if m:
            temp, rocio = float(m.group(2)), float(m.group(4))
            return (-temp if m.group(1) else temp), (-rocio if m.group(3) else rocio)
    return None, None


def _extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """From a DataFrame with FECHA_HORA_REPORTE and METAR, extract wind/temp features."""
    df = df.dropna(subset=["METAR"]).copy()
    df = df[~df["METAR"].str.contains("NIL", na=False)].copy()
    # Orden cronologico antes de rellenar la direccion de los reportes VRB
    df["FECHA_HORA_REPORTE"] = pd.to_datetime(df["FECHA_HORA_REPORTE"], utc=True)
    df = df.dropna(subset=["FECHA_HORA_REPORTE"]).sort_values("FECHA_HORA_REPORTE", kind="stable")

    # Tokenize and clean AUTO
    df["tokens"] = (
        df["METAR"]
        .str.replace(r"\bAUTO\b\s?", "", regex=True, flags=re.IGNORECASE)
        .str.strip()
        .str.split()
    )

    # Filter malformed rows
    df = df[df["tokens"].str.len() >= 4].copy()
    df = df[df["tokens"].str[2].str.len().isin([6, 7, 8, 9, 10])].copy()
    if df.empty:
        raise ValueError("Ningun reporte METAR tiene un formato valido.")

    df["viento_raw"] = df["tokens"].str[2]
    parsed = df["viento_raw"].apply(lambda v: pd.Series(_parse_viento(v), index=["direccion", "intensidad_kt", "rafaga_kt"]))
    df = pd.concat([df, parsed], axis=1)

    temp_rocio = df["tokens"].apply(lambda t: pd.Series(_buscar_temp_rocio(t), index=["temperatura", "rocio"]))
    df = pd.concat([df, temp_rocio], axis=1)

    df["temperatura"] = pd.to_numeric(df["temperatura"], errors="coerce")
    df["rocio"] = pd.to_numeric(df["rocio"], errors="coerce")
    for col, (minimo, maximo) in RANGOS.items():
        df[col] = df[col].where(df[col].between(minimo, maximo))

    # Forward-fill direction for VRB reports
    df["direccion"] = df["direccion"].ffill()

    df = df[df["intensidad_kt"].notnull()].copy()
    df = df[df["direccion"].notnull()].copy()
    df = df[df["direccion"] <= 360].copy()

    # Cap outlier wind speeds
    df.loc[df["intensidad_kt"] > 40, "intensidad_kt"] = np.nan

    df["dir_sin"] = np.sin(np.radians(df["direccion"]))
    df["dir_cos"] = np.cos(np.radians(df["direccion"]))

    df = df.set_index("FECHA_HORA_REPORTE")
    df.index = df.index.round("h")
    df = df[~df.index.duplicated(keep="last")].copy()

    return df


def _resample_and_fill(df: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "dir_sin": "mean",
        "dir_cos": "mean",
        "intensidad_kt": "mean",
        "rafaga_kt": "max",
        "temperatura": "mean",
        "rocio": "mean",
    }
    available = {k: v for k, v in cols.items() if k in df.columns}
    df = df.resample("1h").agg(available)
    df["observada"] = df["intensidad_kt"].notna()

    for col in ["dir_sin", "dir_cos", "intensidad_kt", "temperatura", "rocio"]:
        if col in df.columns:
            df[col] = df[col].interpolate(method="linear")

    if "rafaga_kt" in df.columns:
        df["rafaga_kt"] = df["rafaga_kt"].fillna(0)

    return df


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def _preparar_ventana(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Features horarias sin escalar; ValueError si no alcanzan o no son recientes."""
    if raw_df.empty:
        raise ValueError("No hay reportes METAR validos.")

    df = _resample_and_fill(_extract_features(raw_df))
    df = df.dropna(subset=FEATURES_IN)

    # Se cuentan horas observadas: la interpolacion no crea informacion.
    observadas = int(df["observada"].sum())
    if observadas < N_BACK:
        raise ValueError(
            f"Se necesitan al menos {N_BACK} horas con reporte valido y se obtuvieron {observadas}."
        )
    faltantes = int((~df["observada"].iloc[-N_BACK:]).sum())
    if faltantes > MAX_HORAS_IMPUTADAS:
        raise ValueError(
            f"Faltan {faltantes} de las ultimas {N_BACK} horas; el maximo es {MAX_HORAS_IMPUTADAS}."
        )
    antiguedad = (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds() / 3600
    if antiguedad > MAX_ANTIGUEDAD_HORAS:
        raise ValueError(
            f"El ultimo reporte tiene {antiguedad:.1f} horas; el maximo es {MAX_ANTIGUEDAD_HORAS:g}."
        )
    return df.drop(columns="observada")


def build_feature_matrix(
    metar_strings: Optional[list[str]],
    scaler_X,
    airport_code: str = "SKBO",
) -> tuple[pd.DataFrame, str]:
    """
    Build scaled feature matrix ready for LSTM inference.

    Returns (df_scaled, data_source) where data_source is 'provided' or 'simfac_api'.
    Raises ValueError if the provided reports are too few, too old or from another
    airport, and FuenteNoDisponible if SIMFAC fails or has no usable data.
    """
    if metar_strings is not None:
        raw_df = _parse_metar_strings(metar_strings, airport_code)
        source = "provided"
    else:
        raw_df = _fetch_simfac(airport_code, hours=_DEFAULT_LOOKBACK_HOURS)
        source = "simfac_api"

    try:
        df = _preparar_ventana(raw_df)
    except ValueError as exc:
        if source == "simfac_api":
            raise FuenteNoDisponible(f"SIMFAC no entrego datos utilizables: {exc}") from exc
        raise

    # Scale using pre-trained scaler (transform only, never fit)
    feat_cols = [c for c in FEATURES_IN if c in df.columns]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df[feat_cols] = scaler_X.transform(df[feat_cols])

    return df, source
