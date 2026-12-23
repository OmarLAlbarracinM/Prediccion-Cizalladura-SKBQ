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

try:
    from validacion_metar import OACI, filtrar_aeropuerto
except ImportError:
    from pipelines.validacion_metar import OACI, filtrar_aeropuerto


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="data/raw/skbo_metar.xlsx")
    parser.add_argument("--output", default="data/raw/DATOS_CRUDOS.csv")
    parser.add_argument("--oaci", default=OACI)
    args = parser.parse_args()

    df = pd.read_excel(args.input, dtype=object)
    # Excel codifica el retorno de carro como el texto literal "_x000D_".
    df["TEXTO_REPORTE"] = df["TEXTO_REPORTE"].str.replace("_x000D_", "\r", regex=False)
    limpio = filtrar_aeropuerto(df, "TEXTO_REPORTE", args.oaci)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    limpio.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Leídos {len(df):,} | descartados {len(df) - len(limpio):,} | guardados {len(limpio):,}")


if __name__ == "__main__":
    main()
