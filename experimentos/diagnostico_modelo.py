"""Diagnóstico reproducible del modelo desplegado y de posibles mejoras.

Compara, sobre 2025 (validación), el LSTM en producción con líneas base y con
modelos directos sencillos (gradient boosting). Es la fuente de las cifras de
``docs/PLAN_MEJORA_MODELO.md``. No usa 2026, reservado como prueba final.

Uso (desde la raíz del repositorio)::

    python -m experimentos.diagnostico_modelo
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

RUTA = "data/raw/DATOS_CRUDOS.csv"
HORIZONTES = (1, 3, 6)
VAL = ("2025-01-02", "2025-12-31 17:00")
BASE = ["s", "c", "kt", "temp", "roc"]


def cargar() -> pd.DataFrame:
    """Serie horaria de SKBO desde 2013, sin 2026. La hora h solo usa reportes ya emitidos."""
    d = pd.read_csv(RUTA, usecols=["FECHA_REPORTE", "TEXTO_REPORTE"])
    d = d[~d.TEXTO_REPORTE.str.contains("NIL")]
    txt = d.TEXTO_REPORTE.str.replace(r"\bAUTO\b\s?", "", regex=True)
    viento = txt.str.split().str[2].str.replace(r"[A-Za-z]{3}$", "KT", regex=True)
    v = viento.str.extract(r"^(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT$")
    tr = txt.str.extract(r"(\d{1,3})\s*/\s*(\d{1,3})").astype(float)
    qnh = txt.str.extract(r"\b([AQ])(\d{4})\b")
    p = qnh[1].astype(float).where(qnh[0] != "A", qnh[1].astype(float) * 0.338639)
    o = pd.DataFrame(
        {
            "t": pd.to_datetime(d.FECHA_REPORTE, errors="coerce"),
            "dir": pd.to_numeric(v[0], errors="coerce").ffill(),
            "vrb": v[0].eq("VRB").astype(float),
            "kt": pd.to_numeric(v[1]),
            "g": pd.to_numeric(v[2]).fillna(0),
            "temp": tr[0].where(tr[0].between(-5, 32)),
            "roc": tr[1].where(tr[1].between(-10, 22)),
            "qnh": p.where(p.between(1010, 1045)),
            "ts": txt.str.contains("TS").astype(float),
            "cb": txt.str.contains("CB|TCU").astype(float),
            "ws": txt.str.contains(r"\bWS (?:R\d\d|ALL|RWY|TKOF|LDG)").astype(float),
        }
    )
    o = o[(o.t >= "2012-12-30") & (o.t < "2026-01-01") & o.kt.le(40) & o.dir.le(360)]
    o["h"] = o.t.dt.ceil("h")
    eventos = o.groupby("h")[["ts", "cb", "ws", "g"]].max()
    m = o.sort_values("t").drop_duplicates("h", keep="last").set_index("h")
    m["s"], m["c"] = np.sin(np.radians(m.dir)), np.cos(np.radians(m.dir))
    m = m[BASE + ["qnh", "vrb"]].join(eventos).asfreq("h")
    m["obs"] = m.kt.notna()
    m[BASE + ["qnh"]] = m[BASE + ["qnh"]].interpolate()
    m[["vrb", "ts", "cb", "ws", "g"]] = m[["vrb", "ts", "cb", "ws", "g"]].fillna(0)
    return m


def difang(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def grados(s, c):
    return np.degrees(np.arctan2(s, c)) % 360


def rezagos(m, cols, lags=(0, 1, 2, 3, 5, 8, 12, 17, 19)):
    return pd.DataFrame({f"{c}_{l}": m[c].shift(l) for c in cols for l in lags})


def puntuar(nombre, m, idx, h, d, kt):
    """MAE de velocidad y dirección; dirección también sin VRB ni calma."""
    r = m.loc[idx + pd.Timedelta(hours=h)]
    ok = r.obs.to_numpy()
    e = difang(np.asarray(d), grados(r.s, r.c).to_numpy())
    fijo = ok & r.vrb.eq(0).to_numpy()
    print(
        f"{nombre:34s} H+{h} kt {np.abs(np.asarray(kt) - r.kt.to_numpy())[ok].mean():.2f}"
        f" | dir>=2kt {e[ok & r.kt.ge(2).to_numpy()].mean():.1f}"
        f" | dir sin VRB >=3kt {e[fijo & r.kt.ge(3).to_numpy()].mean():.1f}"
        f" | dir sin VRB >=8kt {e[fijo & r.kt.ge(8).to_numpy()].mean():.1f}"
    )


def referencias(m, idx):
    a = m.loc[idx]
    train = m[:"2024"]
    cl = train.groupby([train.index.month, train.index.hour])[["s", "c", "kt"]].mean()
    for h in HORIZONTES:
        puntuar("persistencia", m, idx, h, grados(a.s, a.c), a.kt)
        f = idx + pd.Timedelta(hours=h)
        q = cl.loc[list(zip(f.month, f.hour))]
        puntuar("climatología mes-hora", m, idx, h, grados(q.s, q.c), q.kt)


def regla_actual(nombre, m, pos, d, kt):
    """Evalúa la regla de alerta vigente (>=30° o >=10 kt entre horas) y el viento fuerte."""
    futuro = pos[:, None] + np.arange(1, 7)
    rd, rk = grados(m.s, m.c).to_numpy()[futuro], m.kt.to_numpy()[futuro]

    def regla(a, b):
        return (difang(a[:, 1:], a[:, :-1]) >= 30 - 1e-6) | (np.abs(np.diff(b, axis=1)) >= 10)

    real, pred = regla(rd, rk), regla(d, kt)
    calma = rk[:, 1:] <= 5
    fuerte = rk >= 15
    print(
        f"{nombre:34s} regla 30°/10kt: ocurre {real.mean():.1%} de horas, {real.any(1).mean():.1%} de ventanas,"
        f" {(real & calma).sum() / real.sum():.0%} con <=5 kt; recall {(real & pred).sum() / real.sum():.2f}"
        f" precisión {(real & pred).sum() / pred.sum():.2f} | real >=15 kt: media {rk[fuerte].mean():.1f}, predicha {kt[fuerte].mean():.1f}"
    )


def lstm(m, idx):
    from app.model import ModelManager

    mm = ModelManager()
    mm.load()
    z = mm.scaler_X.transform(m[BASE].to_numpy()).astype("float32")
    pos = m.index.get_indexer(idx)
    fuentes = {
        "LSTM + temp futura real (notebook)": lambda k: z[pos + k, 3:],
        "LSTM + última temp (arreglo)": lambda k: z[pos, 3:],
        "LSTM + bug API actual": lambda k: z[pos - 10 + k, 3:],
    }
    for nombre, exo in fuentes.items():
        dirs, kts = [], []
        w = np.stack([z[p - 19 : p + 1] for p in pos])
        for h in range(1, 7):
            y = mm.model.predict(w, batch_size=2048, verbose=0)
            w = np.concatenate([w[:, 1:], np.concatenate([y, exo(h)], 1)[:, None]], 1)
            f = mm.scaler_y.inverse_transform(y)
            dirs.append(grados(f[:, 0], f[:, 1]))
            kts.append(f[:, 2].clip(0))
            if h in HORIZONTES:
                puntuar(nombre, m, idx, h, dirs[-1], kts[-1])
        regla_actual(nombre, m, pos, np.stack(dirs, 1), np.stack(kts, 1))


def directos(m, idx):
    reloj = pd.DataFrame({"hora": m.index.hour, "dia": m.index.dayofyear}, index=m.index)
    x0 = rezagos(m, BASE)
    x1 = x0.join(reloj)
    x2 = x1.join(rezagos(m, ["qnh"])).join(rezagos(m, ["vrb", "g", "ts", "cb"], (0, 1, 3)))
    train = m.index[(m.index >= "2013-01-02") & (m.index < "2024-12-31")]
    kw = dict(max_iter=150, max_leaf_nodes=31, random_state=0)
    for nombre, x in {
        "GBM mismas 5 variables": x0,
        "GBM + hora y día del año": x1,
        "GBM + presión, VRB, TS, CB": x2,
    }.items():
        for h in HORIZONTES:
            y = m.shift(-h)
            # Horas imputadas fuera del objetivo.
            t = train[y.obs.loc[train].astype(bool)]
            s, c = (
                HistGradientBoostingRegressor(**kw).fit(x.loc[t], y.loc[t, k]).predict(x.loc[idx])
                for k in ("s", "c")
            )
            kt = HistGradientBoostingRegressor(loss="absolute_error", **kw)
            puntuar(nombre, m, idx, h, grados(s, c), kt.fit(x.loc[t], y.loc[t, "kt"]).predict(x.loc[idx]))

    # Clasificadores para eventos en las próximas 6 h.
    d = pd.Series(grados(m.s, m.c), m.index)
    fuerte = m.kt.ge(8) & m.vrb.eq(0) & m.obs
    previo = fuerte.shift(1, fill_value=False)
    giro = previo & fuerte & (difang(d, d.shift(1)) >= 60 - 1e-6)
    eventos = {"giro >=60° con viento >=8 kt": giro, "viento >=15 kt": m.kt.ge(15), "WS reportado": m.ws.eq(1)}
    for nombre, e in eventos.items():
        y = e.astype(int)[::-1].rolling(6).max()[::-1].shift(-1).fillna(0)
        clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
        p = clf.fit(x2.loc[train], y[train]).predict_proba(x2.loc[idx])[:, 1]
        cl = y[train].groupby([train.month, train.hour]).mean()
        q = cl.loc[list(zip(idx.month, idx.hour))].to_numpy()
        yv = y[idx]
        print(
            f"evento 6h: {nombre:30s} base {yv.mean():.3f} (horas evento {int(e[idx].sum())})"
            f" | GBM AUC {roc_auc_score(yv, p):.3f} AP {average_precision_score(yv, p):.3f}"
            f" | climatología AUC {roc_auc_score(yv, q):.3f} AP {average_precision_score(yv, q):.3f}"
        )


def main() -> None:
    m = cargar()
    idx = m.loc[VAL[0] : VAL[1]].index
    v = m.loc[idx]
    print(f"Horas de validación: {len(idx)} | VRB {v.vrb.mean():.1%} | <=5 kt {v.kt.le(5).mean():.1%} | >=15 kt {v.kt.ge(15).mean():.1%}")
    referencias(m, idx)
    lstm(m, idx)
    directos(m, idx)


if __name__ == "__main__":
    main()
