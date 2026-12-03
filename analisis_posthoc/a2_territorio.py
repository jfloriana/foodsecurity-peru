"""S3: contribución de cada uno de los 13 indicadores territoriales (añadir de a uno y quitar de a uno).

CV de 5 pliegues sobre Desarrollo (StratifiedGroupKFold por hogar, estrato clase x área), semillas 42-44, hiperparámetros
finales del escenario socio, SIN las variables de ingeniería de socio_terr (para aislar los indicadores). Las
probabilidades fuera de muestra solo viven en memoria. IC: bootstrap por conglomerado (500) del delta medio de semillas.
Uso: python -I -X utf8 analisis_posthoc/a2_territorio.py M1 [M2 M3]. Reanudable por variante.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from a2_comun import (NOMBRES, Medidor, boots_conglomerado, dev_val, entrenar_predecir, guardar_parte,  # noqa: E402
                      leer_parte, memoria_gb, registrar)
from comun import ic, resultado  # noqa: E402
from fsai.config import FEATURES_SOCIO_TERR_NUM as TERR  # noqa: E402
from fsai.preprocessing import enriquecer_para_escenario, preparar_matriz  # noqa: E402
from fsai.splits import etiqueta_estrato  # noqa: E402

SEMILLAS = (42, 43, 44)


def correr(m):
    if leer_parte(f"s3_{m}") is not None:
        registrar(f"{m}: territorio ya hecho")
        return
    t0 = time.time()
    dev, _ = dev_val()
    dev = enriquecer_para_escenario(dev, "socio_terr", ingenieria=False)
    assert len(TERR) == 13 and not dev[TERR].isna().all().any()
    r = resultado(m)
    num, cat = r["features_num"], r["features_cat"]
    y, w, g = dev["fies_nivel"].to_numpy().astype(int), dev["factor_expansion"].to_numpy(float), dev["hogar_uid"].to_numpy()
    estr = etiqueta_estrato(dev)
    boots = boots_conglomerado(dev["conglome"])
    sin_dep = [c for c in cat if c != "departamento"]
    variantes = {"base": (num, cat), "todos13": (num + list(TERR), cat),
                 "sin_departamento": (num, sin_dep), "sin_departamento+13": (num + list(TERR), sin_dep)}
    for t in TERR:
        variantes[f"+{t}"] = (num + [t], cat)
        variantes[f"-{t}"] = (num + [x for x in TERR if x != t], cat)
    puntos, reps = {}, {}
    previos = []
    for nom, (n2, c2) in variantes.items():
        hecho = leer_parte(f"s3v_{m}_{nom}")                        # reanudación por variante (solo agregados)
        if hecho is not None:
            puntos[nom], reps[nom] = np.array(hecho["puntos"], float), np.array(hecho["reps"], float)
            previos.append(hecho["segundos"])
            continue
        t1 = time.time()
        X = preparar_matriz(dev, n2, c2)
        pts, rps = [], []
        for s in SEMILLAS:
            p = np.zeros((len(dev), 4))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, estr, g):
                p[te] = entrenar_predecir(m, X, y, g, tr, te, num=n2, cat=c2)
            med = Medidor(y, p)
            pts.append(med(w))
            rps.append(np.array([med(w * b) for b in boots]))
        puntos[nom] = np.array(pts)                                # (semillas, métricas)
        reps[nom] = np.mean(rps, axis=0)                           # (réplicas, métricas), media de semillas
        guardar_parte(f"s3v_{m}_{nom}", {"puntos": puntos[nom], "reps": reps[nom], "segundos": time.time() - t1})
        registrar(f"{m} {nom}: F1 {puntos[nom][:, 0].mean():.4f} AUC {puntos[nom][:, 1].mean():.4f} ({time.time() - t1:.0f} s)")

    def fila(comparacion, indicador, alt, ref):
        out = {"modelo": m, "comparacion": comparacion, "indicador": indicador, "variante": alt, "referencia": ref}
        for j, n in enumerate(NOMBRES):
            d = reps[alt][:, j] - reps[ref][:, j]
            lo, hi = ic(d)
            por_s = puntos[alt][:, j] - puntos[ref][:, j]
            out.update({f"{n}": puntos[alt][:, j].mean(), f"delta_{n}": por_s.mean(), f"delta_{n}_ic_inf": lo,
                        f"delta_{n}_ic_sup": hi, f"delta_{n}_min_semillas": por_s.min(),
                        f"delta_{n}_max_semillas": por_s.max()})
        return out

    filas = [fila("conjunto", "13 indicadores", "todos13", "base"),
             fila("sin_departamento", "departamento", "sin_departamento", "base"),
             fila("sin_departamento", "13 indicadores sin departamento", "sin_departamento+13", "sin_departamento")]
    for t in TERR:
        filas.append(fila("anadir_uno", t, f"+{t}", "base"))              # base + t  menos  base
        filas.append(fila("quitar_uno", t, f"-{t}", "todos13"))           # (13 - t)  menos  13
    base = {n: puntos["base"][:, j].mean() for j, n in enumerate(NOMBRES)}
    guardar_parte(f"s3_{m}", {"filas": filas, "base": base, "segundos": time.time() - t0 + sum(previos), **memoria_gb()})
    registrar(f"== {m} territorio guardado en {time.time() - t0:.0f} s {memoria_gb()}")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        correr(m)
