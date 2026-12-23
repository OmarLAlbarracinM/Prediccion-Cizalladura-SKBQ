"""Verifica los criterios de adopción hora por hora, de la ventana 0 a la 6.

Criterios: error medio (MAE) de dirección < 30° y de velocidad < 5 kt en CADA
tramo (H+1 ... H+6), no solo en el promedio. Cada hora del periodo es un origen
de pronóstico (ventana 0) y ningún modelo recibe información posterior a él.

Uso::

    python -m experimentos.criterios_adopcion
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from experimentos.diagnostico_modelo import BASE, VAL, cargar, difang, grados, rezagos

MAX_DIR, MAX_KT = 30.0, 5.0
TRAMOS = range(1, 7)
SECTORES = 12
REJILLA = np.arange(0, 360, 10)


def bloque_bootstrap(error, dias, n=500):
    """Límite superior unilateral del 95 % del MAE, remuestreando días completos."""
    g = pd.DataFrame({"e": error, "d": dias}).groupby("d").e.agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(0).integers(0, len(g), (n, len(g)))
    return np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), 0.95)


def informe(nombre, m, idx, preds):
    """``preds[h] = (direccion, velocidad)``. Imprime una fila por tramo y el veredicto."""
    print(f"\n{nombre}\ntramo   MAE kt  <=5kt | MAE dir (IC sup)  <=30° | dir >=8 kt | dir incl. VRB >=2 kt | cumple")
    todos, ed_t, ek_t = [], [], []
    for h in TRAMOS:
        r = m.loc[idx + pd.Timedelta(hours=h)]
        ok, dias = r.obs.to_numpy(), idx.date
        d, kt = (np.asarray(x) for x in preds[h])
        ek = np.abs(kt - r.kt.to_numpy())
        ed = difang(d, grados(r.s, r.c).to_numpy())
        valida = ok & r.vrb.eq(0).to_numpy() & r.kt.ge(3).to_numpy()
        fuerte = valida & r.kt.ge(8).to_numpy()
        sup = bloque_bootstrap(ed[valida], dias[valida])
        cumple = sup < MAX_DIR and bloque_bootstrap(ek[ok], dias[ok]) < MAX_KT
        todos.append(cumple)
        ed_t.append(ed[valida])
        ek_t.append(ek[ok])
        print(
            f"{h - 1}->{h}    {ek[ok].mean():5.2f}  {(ek[ok] <= 5).mean():5.1%} | {ed[valida].mean():5.1f} ({sup:.1f})"
            f"  {(ed[valida] <= 30 + 1e-6).mean():11.1%} | {ed[fuerte].mean():9.1f}  |"
            f" {ed[ok & r.kt.ge(2).to_numpy()].mean():8.1f} | {'sí' if cumple else 'NO'}"
        )
    print(f"0->6    {np.concatenate(ek_t).mean():5.2f}         | {np.concatenate(ed_t).mean():5.1f}"
          f"   => {'CUMPLE' if all(todos) else 'NO CUMPLE'} ({sum(todos)}/6 tramos)")


def pred_lstm(m, idx):
    """LSTM en producción con la última temperatura conocida."""
    from app.model import ModelManager

    mm = ModelManager()
    mm.load()
    z = mm.scaler_X.transform(m[BASE].to_numpy()).astype("float32")
    pos = m.index.get_indexer(idx)
    w, out = np.stack([z[p - 19 : p + 1] for p in pos]), {}
    for h in TRAMOS:
        y = mm.model.predict(w, batch_size=2048, verbose=0)
        w = np.concatenate([w[:, 1:], np.concatenate([y, z[pos, 3:]], 1)[:, None]], 1)
        f = mm.scaler_y.inverse_transform(y)
        out[h] = grados(f[:, 0], f[:, 1]), f[:, 2].clip(0)
    return out


def pred_directos(m, idx):
    """GBM directo: vector medio, y sectores con el ángulo de menor error esperado."""
    x = rezagos(m, BASE, (0, 1, 2, 3, 5, 8, 17, 19)).join(rezagos(m, ["vrb"], (0, 1)))
    x["hora"], x["dia"] = x.index.hour, x.index.dayofyear
    train = m.index[(m.index >= "2013-01-02") & (m.index < "2024-12-31")]
    centros = np.arange(SECTORES) * 360 / SECTORES
    costo = difang(centros[:, None], REJILLA[None])
    vector, sectores, confianza = {}, {}, {}
    kw = dict(max_iter=120, random_state=0)
    for h in TRAMOS:
        y = m.shift(-h).loc[train]
        t = train[y.obs.astype(bool)]
        td = train[y.obs.astype(bool) & y.vrb.eq(0) & y.kt.ge(3)]
        kt = HistGradientBoostingRegressor(loss="absolute_error", **kw).fit(x.loc[t], y.kt[t]).predict(x.loc[idx])
        s, c = (HistGradientBoostingRegressor(**kw).fit(x.loc[td], y[k][td]).predict(x.loc[idx]) for k in "sc")
        vector[h] = grados(s, c), kt
        clase = (np.round(grados(y.s, y.c)[td] / (360 / SECTORES)) % SECTORES).astype(int)
        clf = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=15, early_stopping=False, random_state=0)
        p = clf.fit(x.loc[td], clase).predict_proba(x.loc[idx])
        esperado = p @ costo[clf.classes_]
        sectores[h] = REJILLA[esperado.argmin(1)], kt
        confianza[h] = esperado.min(1)
    return vector, sectores, confianza


def cobertura(m, idx, preds, confianza, objetivo=27.0):
    """Publica dirección solo en las horas más seguras.

    El corte usa el error que el propio modelo espera (media <= ``objetivo``,
    con 3° de margen); nunca mira el error observado.
    """
    print("\nDIRECCIÓN SOLO CON CONFIANZA SUFICIENTE\ntramo   horas publicadas | MAE dir publicada (IC sup) | cumple")
    for h in TRAMOS:
        r = m.loc[idx + pd.Timedelta(hours=h)]
        orden = np.sort(confianza[h])
        n = int((np.cumsum(orden) / np.arange(1, len(orden) + 1) <= objetivo).sum())
        sel = confianza[h] <= orden[max(n - 1, 0)]
        valida = sel & r.obs.to_numpy() & r.vrb.eq(0).to_numpy() & r.kt.ge(3).to_numpy()
        e = difang(preds[h][0], grados(r.s, r.c).to_numpy())[valida]
        sup = bloque_bootstrap(e, idx.date[valida])
        print(f"{h - 1}->{h}    {sel.mean():15.1%}  | {e.mean():8.1f} ({sup:.1f})            | {'sí' if sup < MAX_DIR else 'NO'}")


def main() -> None:
    m = cargar()
    idx = m.loc[VAL[0] : VAL[1]].index
    a = m.loc[idx]
    informe("PERSISTENCIA", m, idx, {h: (grados(a.s, a.c), a.kt) for h in TRAMOS})
    informe("LSTM ACTUAL + última temperatura", m, idx, pred_lstm(m, idx))
    vector, sectores, confianza = pred_directos(m, idx)
    informe("GBM DIRECTO (vector medio)", m, idx, vector)
    informe("GBM DIRECTO (sectores, ángulo óptimo)", m, idx, sectores)
    cobertura(m, idx, sectores, confianza)


if __name__ == "__main__":
    main()
