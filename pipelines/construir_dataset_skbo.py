"""Construye ``data/raw/DATOS_CRUDOS.csv`` solo con reportes de SKBO (Bogotá).

El CSV anterior contenía un 91 % de reportes de SKBQ (Barranquilla). La fuente
correcta es ``data/raw/skbo_metar.xlsx`` (estación 417). Se descartan las filas
cuyo texto no empieza por el código OACI esperado y se conservan los registros
``NIL``, que el preprocesamiento ya elimina.

Uso (requiere ``openpyxl``)::

    python pipelines/construir_dataset_skbo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def filtrar_aeropuerto(df: pd.DataFrame, oaci: str = "SKBO") -> pd.DataFrame:
    """Conserva solo los reportes cuyo texto empieza por ``oaci``."""
    es_oaci = df["TEXTO_REPORTE"].astype("string").str.match(rf"{oaci}\b", na=False)
    return df[es_oaci].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/raw/skbo_metar.xlsx")
    parser.add_argument("--output", default="data/raw/DATOS_CRUDOS.csv")
    parser.add_argument("--oaci", default="SKBO")
    args = parser.parse_args()

    df = pd.read_excel(args.input, dtype=object)
    # Excel codifica el retorno de carro como el texto literal "_x000D_".
    df["TEXTO_REPORTE"] = df["TEXTO_REPORTE"].str.replace("_x000D_", "\r", regex=False)
    limpio = filtrar_aeropuerto(df, args.oaci)
    if limpio.empty:
        raise ValueError(f"No hay reportes de {args.oaci} en {args.input}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    limpio.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Leídos {len(df):,} | descartados {len(df) - len(limpio):,} | guardados {len(limpio):,}")


if __name__ == "__main__":
    main()
