"""Pruebas sin red de los errores corregidos en la fase 0 del plan de mejora."""

import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as api
import app.preprocessing as prep
from pipelines import ingestion_new_data, preparar_datos_lstm, prediccion_lstm, preprocesamiento_metar
from pipelines.validacion_metar import anular_fuera_de_rango, filtrar_aeropuerto, leer_temp_rocio

RAIZ = Path(__file__).resolve().parents[1]
FEATURES = prep.FEATURES_IN


def metares(horas=30, fin=None, oaci="SKBO", saltar=()):
    """Un METAR por hora, del más antiguo al más reciente."""
    fin = (fin or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    salida = []
    for i in range(horas):
        atras = horas - 1 - i
        if atras not in saltar:
            t = fin - timedelta(hours=atras)
            salida.append(f"{oaci} {t:%d%H%M}Z {(i * 10) % 360:03d}{4 + i % 5:02d}KT 9999 FEW020 {10 + i % 8}/08 Q1025")
    return salida


def respuesta_simfac(reportes, fin=None):
    fin = (fin or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
    n = len(reportes)
    entradas = [
        {"Date": f"{fin - timedelta(hours=n - 1 - i):%d-%m-%Y %H:%M:%S}", "METAR": m}
        for i, m in enumerate(reportes)
    ]
    return json.dumps({"SKBO": [{"METARES": entradas}]}).encode()


@pytest.fixture(scope="module")
def cliente():
    with TestClient(api.app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def simfac(monkeypatch):
    """Sustituye la red: ``simfac(bytes)`` o ``simfac(excepcion)``."""

    def configurar(resultado):
        def urlopen(*_, **__):
            if isinstance(resultado, Exception):
                raise resultado
            return io.BytesIO(resultado)

        monkeypatch.setattr(prep.urllib.request, "urlopen", urlopen)

    return configurar


# --- Temperatura futura -----------------------------------------------------


def tabla(filas):
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(filas, 5)), columns=FEATURES)


@pytest.mark.parametrize("filas", [20, 26, 30, 50])
def test_exogenas_repiten_el_ultimo_valor(filas):
    df = tabla(filas)
    esperado = np.tile(df[["temperatura", "rocio"]].iloc[-1].to_numpy(np.float32), (6, 1))
    np.testing.assert_array_equal(api._model._get_exog(df, 6), esperado)
    np.testing.assert_array_equal(prediccion_lstm.obtener_exogenas_futuras(df, 6), esperado)


def test_prediccion_no_depende_de_filas_fuera_de_la_ventana(cliente):
    df = tabla(30)
    a = api._model.predict(df, 6)["preds_scaled"]
    b = api._model.predict(df.iloc[-20:], 6)["preds_scaled"]
    np.testing.assert_allclose(a, b, atol=1e-5)


# --- Escalado del pipeline --------------------------------------------------


def correr_preparacion(monkeypatch, salida, *extra):
    entrada = RAIZ / "data/Processed/skbo_ventana.csv"
    monkeypatch.setattr(
        "sys.argv", ["x", "--input", str(entrada), "--output", str(salida), *extra]
    )
    preparar_datos_lstm.main()
    return pd.read_csv(salida, index_col=0, parse_dates=True)


def test_pipeline_y_api_generan_las_mismas_features(monkeypatch, tmp_path):
    monkeypatch.chdir(RAIZ)
    antes = (RAIZ / "models/scaler_X.pkl").read_bytes(), (RAIZ / "models/scaler_y.pkl").read_bytes()
    pipeline = correr_preparacion(monkeypatch, tmp_path / "o.csv")
    despues = (RAIZ / "models/scaler_X.pkl").read_bytes(), (RAIZ / "models/scaler_y.pkl").read_bytes()
    assert antes == despues, "preparar datos no debe tocar los scalers del entrenamiento"

    crudo = pd.read_csv(RAIZ / "data/Processed/skbo_ventana.csv")[["FECHA_HORA_REPORTE", "METAR"]]
    df = prep._resample_and_fill(prep._extract_features(crudo))
    esperado = joblib.load(RAIZ / "models/scaler_X.pkl").transform(df[FEATURES].to_numpy())
    np.testing.assert_allclose(pipeline[FEATURES].to_numpy(), esperado, atol=1e-9)


def test_fit_scalers_es_explicito(monkeypatch, tmp_path):
    base = tmp_path / "modelos" / "scaler"
    with pytest.raises(FileNotFoundError):
        correr_preparacion(monkeypatch, tmp_path / "o.csv", "--scalers", str(base))
    df = correr_preparacion(monkeypatch, tmp_path / "o.csv", "--scalers", str(base), "--fit-scalers")
    np.testing.assert_allclose(df[FEATURES].mean(), 0, atol=1e-9)
    scaler_y = joblib.load(base.with_name("scaler_y.pkl"))
    assert 1 < scaler_y.mean_[2] < 15, "scaler_y debe ajustarse en nudos, no sobre datos escalados"


# --- Rangos y aeropuerto ----------------------------------------------------


def test_temperaturas_imposibles_se_anulan():
    df = anular_fuera_de_rango(pd.DataFrame({"temperatura": [14, 717], "rocio": [809, 9]}))
    assert df.isna().to_numpy().tolist() == [[False, True], [True, False]]


@pytest.mark.parametrize(
    "texto, esperado", [("R14L/0550 14/M01=", (14, -1)), ("M02/M05", (-2, -5)), ("13/11==", (13, 11))]
)
def test_lectura_de_temperatura(texto, esperado):
    assert leer_temp_rocio(texto.split()) == esperado
    assert prep._buscar_temp_rocio(texto.split()) == esperado


def test_archivo_de_otro_aeropuerto_se_rechaza():
    mezcla = pd.DataFrame({"T": ["SKBQ 010000Z"] * 91 + ["SKBO 010000Z"] * 9})
    with pytest.raises(ValueError, match="SKBO"):
        filtrar_aeropuerto(mezcla, "T")
    casi = pd.DataFrame({"T": ["SKBO 010000Z"] * 99 + ["SKGY 010000Z"]})
    assert len(filtrar_aeropuerto(casi, "T")) == 99


def test_preprocesamiento_e_ingesta_rechazan_otro_aeropuerto(monkeypatch, tmp_path):
    cols = {"FECHA_REPORTE": ["2024-01-01"], "HORA_REPORTE": ["2024-01-01"], "TIPO_REPORTE": ["METAR"]}
    malo, bueno = tmp_path / "malo.csv", tmp_path / "bueno.csv"
    pd.DataFrame({**cols, "TEXTO_REPORTE": ["SKBQ 010000Z 09005KT 9999 28/24"]}).to_csv(malo, index=False, sep=";")
    pd.DataFrame({**cols, "TEXTO_REPORTE": ["SKBO 010000Z 09005KT 9999 14/10"]}).to_csv(bueno, index=False)
    original = bueno.read_bytes()
    monkeypatch.setattr("sys.argv", ["x", "--raw", str(bueno), "--new", str(malo), "--backup-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="SKBO"):
        ingestion_new_data.main()
    assert bueno.read_bytes() == original

    barranquilla = tmp_path / "b.csv"
    pd.read_csv(malo, sep=";").to_csv(barranquilla, index=False)
    with pytest.raises(ValueError, match="SKBO"):
        preprocesamiento_metar.ejecutar_pipeline(barranquilla, tmp_path / "s.csv")


def test_dataset_crudo_es_de_bogota():
    texto = pd.read_csv(RAIZ / "data/raw/DATOS_CRUDOS.csv", usecols=["TEXTO_REPORTE"]).TEXTO_REPORTE
    assert texto.str.startswith("SKBO").all()


# --- Fechas y reportes enviados por el usuario ------------------------------


@pytest.mark.parametrize(
    "ahora, dia, esperado",
    [
        ((2026, 12, 1, 5), 30, (2026, 11, 30)),
        ((2026, 1, 1, 5), 31, (2025, 12, 31)),
        ((2026, 3, 1, 5), 28, (2026, 2, 28)),
        ((2026, 3, 1, 5), 31, (2026, 1, 31)),
        ((2026, 12, 23, 5), 23, (2026, 12, 23)),
    ],
)
def test_fecha_cruza_fin_de_mes(ahora, dia, esperado):
    ahora = datetime(*ahora, tzinfo=timezone.utc)
    fecha = prep._resolver_fecha(dia, 4, 0, ahora)
    assert (fecha.year, fecha.month, fecha.day) == esperado


def test_ventana_que_cruza_mes_es_continua():
    fin = datetime(2026, 12, 1, 5, tzinfo=timezone.utc)
    df = prep._parse_metar_strings(metares(30, fin), ahora=fin)
    assert (df.FECHA_HORA_REPORTE.diff().dropna() == pd.Timedelta(hours=1)).all()


def test_vrb_usa_la_direccion_anterior_en_el_tiempo():
    fin = datetime(2026, 5, 10, 2, tzinfo=timezone.utc)
    lista = ["SKBO 100000Z 09005KT 9999 14/10", "SKBO 100100Z VRB02KT 9999 14/10", "SKBO 100200Z 27005KT 9999 14/10"]
    for orden in (lista, lista[::-1]):
        df = prep._extract_features(prep._parse_metar_strings(orden, ahora=fin))
        assert df.direccion.tolist() == [90, 90, 270]


def test_predict_valido(cliente):
    r = cliente.post("/predict", json={"metar_observations": metares()})
    assert r.status_code == 200, r.text
    assert len(r.json()["forecast"]) == 6 and r.json()["data_source"] == "provided"


def test_predict_no_depende_del_orden_ni_del_prefijo(cliente):
    normal = metares()
    otro = ["METAR " + m for m in reversed(normal)]
    a, b = (cliente.post("/predict", json={"metar_observations": x}).json()["forecast"] for x in (normal, otro))
    assert a == b


@pytest.mark.parametrize(
    "reportes, mensaje",
    [
        (metares(10), "al menos 20"),
        (["basura"] * 25, "No hay reportes"),
        ([], "No hay reportes"),
        (["SKBO 010000Z //////KT 9999"] * 25, "al menos 20|formato"),
        (metares(30, datetime.now(timezone.utc) - timedelta(hours=35)), "ultimo reporte"),
        (metares(30, oaci="SKBQ"), "SKBO"),
        ([metares(30)[0], metares(30)[-1]], "al menos 20"),
        (metares(30, saltar=(3, 4, 5, 6, 7)), "Faltan 5"),
    ],
    ids=["pocos", "basura", "vacia", "viento ilegible", "viejos", "otro aeropuerto", "solo extremos", "huecos"],
)
def test_predict_rechaza_reportes_no_utilizables(cliente, reportes, mensaje):
    r = cliente.post("/predict", json={"metar_observations": reportes})
    assert r.status_code == 400, r.text
    import re

    assert re.search(mensaje, r.json()["detail"])


def test_predict_tolera_un_hueco_corto(cliente):
    r = cliente.post("/predict", json={"metar_observations": metares(30, saltar=(3, 4))})
    assert r.status_code == 200, r.text


# --- SIMFAC y estado del servicio -------------------------------------------


def test_simfac_disponible(cliente, simfac):
    simfac(respuesta_simfac(metares()))
    r = cliente.post("/predict", json={})
    assert r.status_code == 200, r.text
    assert r.json()["data_source"] == "simfac_api"


@pytest.mark.parametrize(
    "resultado",
    [
        urllib.error.URLError("caida"),
        TimeoutError("lento"),
        b"<html>mantenimiento</html>",
        b"{}",
        b"[]",
        respuesta_simfac(metares(5)),
        respuesta_simfac(metares(), datetime.now(timezone.utc) - timedelta(hours=12)),
    ],
    ids=["caida", "timeout", "html", "vacia", "formato", "pocos", "atrasada"],
)
def test_simfac_no_utilizable_devuelve_503(cliente, simfac, resultado):
    simfac(resultado)
    assert cliente.post("/predict", json={}).status_code == 503


def test_health_refleja_si_el_modelo_esta_cargado(cliente, monkeypatch):
    assert cliente.get("/health").status_code == 200
    monkeypatch.setattr(api._model, "model", None)
    r = cliente.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "error"
