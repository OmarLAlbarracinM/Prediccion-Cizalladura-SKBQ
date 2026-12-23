#!/usr/bin/env python3
"""
Pipeline completo de preparación de datos para LSTM.
Replica exactamente las transformaciones del notebook Prueba_LSTM_pred_cizalladura.ipynb.

Entrada: CSV crudo con columnas METAR (ej. skbo_ventana.csv)
Salida : CSV listo para entrenamiento + scalers .pkl
"""

import argparse
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

try:
    from validacion_metar import OACI, anular_fuera_de_rango, filtrar_aeropuerto, leer_temp_rocio
except ImportError:
    from pipelines.validacion_metar import OACI, anular_fuera_de_rango, filtrar_aeropuerto, leer_temp_rocio


def cargar_datos(ruta: Path) -> pd.DataFrame:
    """Carga el CSV crudo con reportes METAR y valida su contenido.

    Args:
        ruta: Ruta del archivo CSV con columna ``METAR``.

    Returns:
        DataFrame con los datos cargados.
    """
    df = pd.read_csv(ruta)
    print(f"Dataset cargado: {df.shape}")
    return df


def eliminar_registros_nil(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina reportes METAR con contenido 'NIL'.

    Los reportes NIL indican que el reporte no estuvo disponible.
    Se eliminan porque no contienen información meteorológica útil.

    Args:
        df: DataFrame con columna ``METAR``.

    Returns:
        DataFrame filtrado sin registros NIL.
    """
    total = len(df)
    invalid = df["METAR"].str.contains("NIL", na=False).sum()
    print(f"Registros NIL: {invalid} ({invalid / total * 100:.2f}%)")
    df = df[~df["METAR"].str.contains("NIL", na=False)].copy()
    print(f"Registros válidos: {len(df)} (eliminados: {total - len(df)})")
    return df


def normalizar_fechas(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte fechas a datetime y extrae componentes temporales.

    Crea columnas ``Año``, ``Mes``, ``Dia``, ``Hora`` y elimina
    registros con año 1900 (fechas inválidas del sistema fuente).

    Args:
        df: DataFrame con columna ``FECHA_HORA_REPORTE``.

    Returns:
        DataFrame con fechas normalizadas.
    """
    df["FECHA_HORA_REPORTE"] = pd.to_datetime(
        df["FECHA_HORA_REPORTE"].astype(str), errors="coerce"
    )
    invalidas = df["FECHA_HORA_REPORTE"].isna().sum()
    if invalidas:
        print(f"  Advertencia: {invalidas} fechas inválidas")

    df["Año"] = df["FECHA_HORA_REPORTE"].dt.year
    df["Mes"] = df["FECHA_HORA_REPORTE"].dt.month
    df["Dia"] = df["FECHA_HORA_REPORTE"].dt.day
    df["Hora"] = df["FECHA_HORA_REPORTE"].dt.hour

    if (df["Año"] == 1900).any():
        n = (df["Año"] == 1900).sum()
        df = df[df["Año"] != 1900].copy()
        print(f"  Eliminados {n} registros con año 1900")

    print(
        f"  Rango: {df['FECHA_HORA_REPORTE'].min()} a {df['FECHA_HORA_REPORTE'].max()}"
    )
    return df


def tokenizar_y_limpiar_metar(df: pd.DataFrame) -> pd.DataFrame:
    """Tokeniza el texto METAR y filtra registros malformados.

    Elimina la keyword ``AUTO`` (reporte automático), valida que el
    token del aeródromo tenga 4 caracteres, la hora zulú 6-7, y el
    campo de viento 6-10 caracteres.

    Args:
        df: DataFrame con columna ``METAR``.

    Returns:
        DataFrame con columna ``tokens`` y registros filtrados.
    """
    patron_auto = r"\bAUTO\b\s?"
    df["TEXTO_REPORTE_CLEAN"] = (
        df["METAR"]
        .str.replace(patron_auto, "", regex=True, flags=re.IGNORECASE)
        .str.strip()
    )
    df["tokens"] = df["TEXTO_REPORTE_CLEAN"].str.split()
    print(f"  Tokens de ejemplo: {df['tokens'].iloc[0][:5]}")

    df = df[df["tokens"].str[0].str.len() == 4].copy()
    print(f"  Después de limpiar aeródromo: {len(df)}")

    df = df[df["tokens"].str[1].str.len().isin([6, 7])].copy()
    print(f"  Después de limpiar hora: {len(df)}")

    df = df[df["tokens"].str[2].str.len().isin([6, 7, 8, 9, 10])].copy()
    print(f"  Después de limpiar viento: {len(df)}")
    return df


def extraer_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae viento, temperatura y rocío de los tokens METAR.

    El viento se extrae del token posicional [2]. La temperatura y
    el rocío se buscan en todos los tokens porque su posición varía
    según la cantidad de grupos de nubosidad; los valores imposibles
    se anulan.

    Args:
        df: DataFrame con columna ``tokens``.

    Returns:
        DataFrame con columnas ``viento``, ``temperatura`` y ``rocio``.
    """
    df["viento"] = df["tokens"].str[2]
    print(f"  Columna 'viento' extraída de tokens[2]")

    pares = [leer_temp_rocio(t) for t in df["tokens"]]
    df[["temperatura", "rocio"]] = pd.DataFrame(pares, index=df.index, dtype=float)
    df = anular_fuera_de_rango(df)
    print(
        f"  Temperatura/Rocío extraídos. Nulos temperatura: {df['temperatura'].isna().sum()}"
    )
    return df


def seleccionar_columnas_base(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce el DataFrame a las columnas necesarias para el modelo.

    Conserva: fecha, METAR crudo, año/mes/día/hora, viento,
    temperatura y rocío. Descarta columnas auxiliares de tokenización.

    Args:
        df: DataFrame con todas las columnas extraídas.

    Returns:
        DataFrame reducido a las columnas base.
    """
    cols = [
        "FECHA_HORA_REPORTE",
        "METAR",
        "Año",
        "Mes",
        "Dia",
        "Hora",
        "viento",
        "temperatura",
        "rocio",
    ]
    df = df[[c for c in cols if c in df.columns]].copy()
    print(f"  Columnas base: {list(df.columns)}")
    return df


def procesar_viento(df: pd.DataFrame) -> pd.DataFrame:
    """Parsea, limpia y transforma el campo de viento.

    Operaciones:
        1. Parsea ``direccion``, ``intensidad_kt`` y ``rafaga_kt`` con regex.
        2. Forward-fill de dirección para reportes VRB.
        3. Cap de intensidad a 40 kt (valores superiores son outliers).
        4. Redondeo del índice temporal a hora completa y deduplicación.
        5. Conversión de dirección a componentes ``dir_sin`` y ``dir_cos``.

    Args:
        df: DataFrame con columna ``viento``.

    Returns:
        DataFrame con columnas de viento procesadas.
    """
    df["FECHA_REPORTE"] = pd.to_datetime(df["FECHA_HORA_REPORTE"])
    df.set_index("FECHA_REPORTE", inplace=True)
    df.drop(columns=["Año", "Mes", "Dia", "Hora"], inplace=True, errors="ignore")

    df = df[df["viento"].notna()].copy()
    print(f"  Después de eliminar nulos en viento: {len(df)}")

    df["viento"] = df["viento"].str.replace(r"[A-Za-z]{3}$", "KT", regex=True)

    def parse_viento(cadena):
        if pd.isna(cadena) or not isinstance(cadena, str):
            return pd.Series([None, None, None])
        patron = r"^(\d{3}|VRB)(\d{2,3})(G\d{2,3})?KT$"
        m = re.match(patron, cadena)
        if m:
            direccion = float(m.group(1)) if m.group(1) != "VRB" else None
            velocidad = float(m.group(2))
            rafaga = float(m.group(3)[1:]) if m.group(3) else 0.0
            return pd.Series([direccion, velocidad, rafaga])
        return pd.Series([None, None, None])

    df[["direccion", "intensidad_kt", "rafaga_kt"]] = df["viento"].apply(parse_viento)

    df["direccion"] = df["direccion"].ffill()
    df = df[df["viento"].str.len() > 6].copy()
    df = df[df["intensidad_kt"].notnull()].copy()
    df = df[df["direccion"] <= 360].copy()
    print(f"  Después de filtros de viento: {len(df)}")

    umbral_maximo = 40
    df.loc[df["intensidad_kt"] > umbral_maximo, "intensidad_kt"] = np.nan
    print(f"  Capping intensidad > {umbral_maximo} kt aplicado")

    df.index = df.index.round("h")
    df = df[~df.index.duplicated(keep="last")].copy()
    print(f"  Después de redondear y deduplicar: {len(df)}")

    df["dir_sin"] = np.sin(np.radians(df["direccion"]))
    df["dir_cos"] = np.cos(np.radians(df["direccion"]))
    return df


def resamplear_e_interpolar(df: pd.DataFrame) -> pd.DataFrame:
    """Resamplea a frecuencia horaria e interpola gaps.

    Reglas de agregación:
        - ``dir_sin``, ``dir_cos``, ``intensidad_kt``, ``temperatura``,
          ``rocio``: media.
        - ``rafaga_kt``: máximo (peor caso).

    La interpolación lineal se aplica a todas las features excepto
    ráfaga (se rellena con 0).

    Args:
        df: DataFrame con índice temporal.

    Returns:
        DataFrame a frecuencia horaria con gaps interpolados.
    """
    cols_numericas = [
        "dir_sin",
        "dir_cos",
        "intensidad_kt",
        "rafaga_kt",
        "temperatura",
        "rocio",
    ]
    for col in cols_numericas:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    reglas = {
        "dir_sin": "mean",
        "dir_cos": "mean",
        "intensidad_kt": "mean",
        "rafaga_kt": "max",
        "temperatura": "mean",
        "rocio": "mean",
    }
    reglas = {k: v for k, v in reglas.items() if k in df.columns}
    df = df.resample("1h").agg(reglas)

    for col in ["dir_sin", "dir_cos", "intensidad_kt", "temperatura", "rocio"]:
        if col in df.columns:
            df[col] = df[col].interpolate(method="linear")

    if "rafaga_kt" in df.columns:
        df["rafaga_kt"] = df["rafaga_kt"].fillna(0)

    df = df.asfreq("h")
    print(f"  Valores nulos por columna:\n{df.isnull().sum()}")
    print(f"  Frecuencia: {df.index.freq}")
    return df


# Ruta central donde se almacenan los scalers
RUTA_SCALERS = Path("models")


def normalizar_con_scaler(
    df: pd.DataFrame, ruta_scalers: Path = RUTA_SCALERS / "scaler", ajustar: bool = False
) -> None:
    """Escala las 5 features una sola vez, con ``scaler_X``.

    ``scaler_y`` solo sirve para desescalar la salida del modelo. Con
    ``ajustar=True`` se recalculan ambos y se sobrescriben en disco.
    """
    features_modelo = ["dir_sin", "dir_cos", "intensidad_kt", "temperatura", "rocio"]
    targets = ["dir_sin", "dir_cos", "intensidad_kt"]
    ruta_scaler_x = ruta_scalers.with_name("scaler_X.pkl")
    ruta_scaler_y = ruta_scalers.with_name("scaler_y.pkl")

    if ajustar:
        scaler_X = StandardScaler().fit(df[features_modelo].to_numpy())
        scaler_y = StandardScaler().fit(df[targets].to_numpy())
        ruta_scaler_x.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler_X, ruta_scaler_x)
        joblib.dump(scaler_y, ruta_scaler_y)
        print(f"  Scalers recalculados y guardados en {ruta_scaler_x.parent}")
    else:
        if not ruta_scaler_x.exists():
            raise FileNotFoundError(
                f"No existe {ruta_scaler_x}. Usa --fit-scalers solo para entrenar un modelo nuevo."
            )
        scaler_X = joblib.load(ruta_scaler_x)
        print(f"  Usando los scalers del entrenamiento: {ruta_scaler_x}")

    df[features_modelo] = scaler_X.transform(df[features_modelo].to_numpy())


def exportar_dataset(df: pd.DataFrame, ruta_csv: Path) -> None:
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_csv, index=True)
    print(
        f"  CSV exportado: {ruta_csv} ({df.shape[0]} registros x {df.shape[1]} columnas)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline completo de preparación de datos LSTM (replica Prueba_LSTM_pred_cizalladura.ipynb)"
    )
    parser.add_argument(
        "--input",
        default="data/Processed/skbo_ventana.csv",
        help="Ruta del CSV crudo con METAR (default: data/Processed/skbo_ventana.csv)",
    )
    parser.add_argument(
        "--output",
        default="data/Processed/skbo_ventana_transformada.csv",
        help="Ruta del CSV transformado (default: data/Processed/skbo_ventana_transformada.csv)",
    )
    parser.add_argument(
        "--scalers",
        default=str(RUTA_SCALERS / "scaler"),
        help="Ruta base de los scalers (default: models/scaler)",
    )
    parser.add_argument(
        "--fit-scalers",
        action="store_true",
        help="Recalcula y SOBRESCRIBE los scalers. Solo para entrenar un modelo nuevo",
    )
    parser.add_argument("--oaci", default=OACI, help=f"Aeropuerto esperado (default: {OACI})")
    args = parser.parse_args()

    ruta_entrada = Path(args.input).resolve()
    ruta_salida = Path(args.output).resolve()
    ruta_scalers = Path(args.scalers).resolve()

    print("=" * 60)
    print("PIPELINE COMPLETO DE PREPARACIÓN DE DATOS LSTM")
    print("=" * 60)
    print(f"INPUT : {ruta_entrada}")
    print(f"OUTPUT: {ruta_salida}")
    print(f"SCALERS: {ruta_scalers} (modo {'fit' if args.fit_scalers else 'transform'})")

    print("\n[1/8] Cargando datos...")
    df = filtrar_aeropuerto(cargar_datos(ruta_entrada), "METAR", args.oaci)

    print("\n[2/8] Eliminando registros NIL...")
    df = eliminar_registros_nil(df)

    print("\n[3/8] Normalizando fechas...")
    df = normalizar_fechas(df)

    print("\n[4/8] Tokenizando y limpiando METAR...")
    df = tokenizar_y_limpiar_metar(df)

    print("\n[5/8] Extrayendo temperatura y rocío...")
    df = extraer_variables(df)

    print("\n[6/8] Seleccionando columnas base...")
    df = seleccionar_columnas_base(df)

    print("\n[7/8] Procesando viento (parse, componentes, resample)...")
    df = procesar_viento(df)
    df = resamplear_e_interpolar(df)

    print("\n[8/8] Normalizando con StandardScaler y exportando...")
    normalizar_con_scaler(df, ruta_scalers, ajustar=args.fit_scalers)
    exportar_dataset(df, ruta_salida)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETADO EXITOSAMENTE")
    print("=" * 60)


if __name__ == "__main__":
    main()
