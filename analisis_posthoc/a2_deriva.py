"""S1c (descriptivo): deriva por trimestre de entrevista en 2025.

1) Prevalencia y composición por trimestre (todos los hogares con FIES completa).
2) Desempeño de los modelos YA FIJADOS en Prueba por trimestre (predicciones guardadas; no se ajusta nada).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from a2_comun import Medidor, boots_conglomerado, fila_metricas, guardar_parte, registrar  # noqa: E402
from a2_rasch import distribucion, equiparar, prevalencia  # noqa: E402
from comun import MODELOS, ic, prueba_alineada, datos  # noqa: E402
from rasch import ajustar  # noqa: E402


def correr():
    df = datos()
    df = df[df["fies_nivel"].notna()].reset_index(drop=True)
    X = df[[f"fies_q{i}" for i in range(1, 9)]].to_numpy(float)
    raw, w = X.sum(1).astype(int), df["factor_expansion"].to_numpy(float)
    b = ajustar(X, w)["severidad"]
    eq = equiparar(b)
    trim = ((df["mes"].astype(int).to_numpy() - 1) // 3) + 1
    boots = boots_conglomerado(df["conglome"])
    y = df["fies_nivel"].to_numpy().astype(int)
    prev = []
    for q in (1, 2, 3, 4):
        s = trim == q
        fila = {"trimestre": q, "n": int(s.sum())}
        for nom, v in (("prevalencia_modsev", y >= 2), ("prevalencia_severa", y == 3),
                       ("pobreza_monetaria", df["pobreza_monetaria"].fillna(0).to_numpy(float) == 1),
                       ("rural", (df["area"] == "R").to_numpy())):
            v = np.asarray(v, float)
            punto = np.average(v[s], weights=w[s])
            lo, hi = ic([np.average(v[s], weights=w[s] * m[s]) for m in boots])
            fila.update({nom: punto, f"{nom}_ic_inf": lo, f"{nom}_ic_sup": hi})
        fila["fao_equiparada_modsev"] = prevalencia(b, eq, distribucion(raw[s], w[s]))[0][0]
        fila["gasto_pc_medio"] = float(np.average(df.loc[s, "gasto_pc"], weights=w[s]))
        # Rasch libre por trimestre y su equiparación (¿cambia el funcionamiento de los ítems?)
        bq = ajustar(X[s], w[s])["severidad"]
        fila["max_dif_severidad_vs_anual"] = float(np.abs(bq - b).max())
        prev.append(fila)

    te, P, yt, wt = prueba_alineada()
    tq = ((te["mes"].astype(int).to_numpy() - 1) // 3) + 1
    bt = boots_conglomerado(te["conglome"])
    perf = []
    for m in MODELOS:
        for q in (1, 2, 3, 4):
            s = np.flatnonzero(tq == q)
            med = Medidor(yt, P[m], s)
            perf.append({"modelo": m, "trimestre": q, "n": int(len(s)), "n_severa": int((yt[s] == 3).sum()),
                         **fila_metricas(med, wt, bt)})
    guardar_parte("s1_deriva", {"prevalencia": prev, "prueba_por_trimestre": perf})
    for f in prev:
        registrar(f"T{f['trimestre']} n={f['n']} modsev {f['prevalencia_modsev']:.4f} severa {f['prevalencia_severa']:.4f}")


if __name__ == "__main__":
    correr()
