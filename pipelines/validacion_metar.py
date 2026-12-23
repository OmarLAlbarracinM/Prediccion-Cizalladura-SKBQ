"""Validaciones comunes de reportes METAR para los pipelines."""

from __future__ import annotations

import re

import pandas as pd

OACI = "SKBO"
MAX_FRACCION_AJENA = 0.05
# Rangos físicamente posibles en El Dorado; fuera de ellos es error de digitación.
RANGOS = {"temperatura": (-10, 35), "rocio": (-20, 25)}
TEMP_ROCIO = re.compile(r"^(M?)(\d{1,2})/(M?)(\d{1,2})=*$")


def filtrar_aeropuerto(df: pd.DataFrame, columna: str, oaci: str = OACI) -> pd.DataFrame:
    """Descarta reportes de otro aeropuerto.

    Unas pocas filas ajenas son errores de digitación y se descartan. Si superan
    ``MAX_FRACCION_AJENA``, el archivo es de otro aeropuerto y se rechaza.
    """
    propio = df[columna].astype("string").str.match(rf"\s*{oaci}\b", na=False).astype(bool)
    ajenas = int((~propio).sum())
    if len(df) == 0 or ajenas / len(df) > MAX_FRACCION_AJENA:
        raise ValueError(
            f"Se esperaban reportes de {oaci}, pero {ajenas:,} de {len(df):,} filas no lo son."
        )
    if ajenas:
        print(f"  Descartadas {ajenas} filas que no son de {oaci}")
    return df[propio].copy()


def leer_temp_rocio(tokens) -> tuple[float, float]:
    """Extrae temperatura y rocío en °C (``M`` indica bajo cero); NaN si no hay."""
    for token in tokens if isinstance(tokens, (list, tuple)) else []:
        m = TEMP_ROCIO.match(token)
        if m:
            return tuple(
                -float(v) if signo else float(v)
                for signo, v in ((m[1], m[2]), (m[3], m[4]))
            )
    return float("nan"), float("nan")


def anular_fuera_de_rango(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte en NaN las temperaturas y rocíos imposibles."""
    for col, (minimo, maximo) in RANGOS.items():
        if col in df.columns:
            valores = pd.to_numeric(df[col], errors="coerce")
            df[col] = valores.where(valores.between(minimo, maximo))
    return df
