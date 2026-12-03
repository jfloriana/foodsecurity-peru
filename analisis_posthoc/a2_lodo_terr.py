"""S3 (extensión exploratoria): ¿los 13 indicadores ayudan a transferir a un departamento no visto?

Departamento excluido sobre Desarrollo: socio frente a socio + 13 indicadores (sin ingeniería de variables), mismos
hogares y particiones; IC bootstrap por conglomerado (500). Uso: python -I -X utf8 analisis_posthoc/a2_lodo_terr.py M2.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from a2_comun import (Medidor, boots_conglomerado, dev_val, entrenar_predecir, fila_delta, fila_metricas,  # noqa: E402
                      guardar_parte, leer_parte, memoria_gb, registrar)
from comun import resultado  # noqa: E402
from fsai.config import FEATURES_SOCIO_TERR_NUM as TERR  # noqa: E402
from fsai.preprocessing import enriquecer_para_escenario, preparar_matriz  # noqa: E402
from fsai.validation import particiones_lodo  # noqa: E402


def correr(m):
    if leer_parte(f"s3lodo_{m}") is not None:
        registrar(f"{m}: ya hecho")
        return
    t0 = time.time()
    dev, _ = dev_val()
    dev = enriquecer_para_escenario(dev, "socio_terr", ingenieria=False)
    r = resultado(m)
    y, w, g = dev["fies_nivel"].to_numpy().astype(int), dev["factor_expansion"].to_numpy(float), dev["hogar_uid"].to_numpy()
    boots = boots_conglomerado(dev["conglome"])
    parts = particiones_lodo(dev)
    pred = {}
    for nom, num in (("socio", r["features_num"]), ("socio+13", r["features_num"] + list(TERR))):
        X = preparar_matriz(dev, num, r["features_cat"])
        p = np.zeros((len(dev), 4))
        for pa in parts:
            p[pa[1]] = entrenar_predecir(m, X, y, g, pa[0], pa[1], num=num, cat=r["features_cat"])
        pred[nom] = p
        registrar(f"{m} departamento excluido {nom} listo ({time.time() - t0:.0f} s)")
    base, alt = Medidor(y, pred["socio"]), Medidor(y, pred["socio+13"])
    filas = [{"modelo": m, "variables": "socio", **fila_metricas(base, w, boots)},
             {"modelo": m, "variables": "socio+13 indicadores", **fila_metricas(alt, w, boots), **fila_delta(alt, base, w, boots)}]
    guardar_parte(f"s3lodo_{m}", {"filas": filas, "segundos": time.time() - t0, **memoria_gb()})
    registrar(f"== {m} lodo territorial: dAUC {filas[1]['delta_auc_macro_ovr']:+.4f} dF1 {filas[1]['delta_f1_macro']:+.4f}")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        correr(m)
