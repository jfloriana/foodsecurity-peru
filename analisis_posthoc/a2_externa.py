"""S1 + S2 (esquemas): validación interna-externa y esquemas V1, V1c, V2 (departamento, región), V3 y temporal.

Uso: python -I -X utf8 analisis_posthoc/a2_externa.py M1 [M2 ...]
Todo sobre DESARROLLO, hiperparámetros del modelo final, sin Optuna, sin Prueba. Reanudable por (modelo, esquema).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from a2_comun import (Medidor, boots_conglomerado, dev_val, entrenar_predecir, fila_delta, fila_metricas,  # noqa: E402
                      guardar_parte, leer_parte, memoria_gb, registrar)
from comun import resultado  # noqa: E402
from fsai.preprocessing import preparar_matriz  # noqa: E402
from fsai.splits import etiqueta_estrato  # noqa: E402
from fsai.validation import particiones_area, particiones_lodo, particiones_macroregion  # noqa: E402

ESQUEMAS = ["V1", "V1c", "V2_macro", "V3", "temporal", "V2_lodo"]


def contexto(codigo):
    dev, _ = dev_val()
    r = resultado(codigo)
    X = preparar_matriz(dev, r["features_num"], r["features_cat"])
    c = {"dev": dev, "X": X, "y": dev["fies_nivel"].to_numpy().astype(int),
         "w": dev["factor_expansion"].to_numpy(float), "g": dev["hogar_uid"].to_numpy(),
         "cong": dev["conglome"].astype(str).to_numpy(), "boots": boots_conglomerado(dev["conglome"])}
    c["estr"] = etiqueta_estrato(dev)
    return c


def predecir(codigo, c, pliegues, etiqueta):
    """Predicción fuera de muestra sobre las filas evaluadas en ``pliegues`` (NaN en el resto)."""
    p = np.full((len(c["y"]), 4), np.nan)
    for k, (tr, te) in enumerate(pliegues):
        t0 = time.time()
        p[te] = entrenar_predecir(codigo, c["X"], c["y"], c["g"], tr, te)
        registrar(f"{codigo} {etiqueta} pliegue {k + 1}/{len(pliegues)} {time.time() - t0:.1f} s")
    return p


def kfold(c, grupos):
    return list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(c["X"], c["estr"], grupos))


def descr(c, s):
    y, w = c["y"][s], c["w"][s]
    return {"n": int(len(s)), "n_conglomerados": int(len(set(c["cong"][s]))), "positivos_modsev": int((y >= 2).sum()),
            "n_severa": int((y == 3).sum()), "prevalencia_modsev": float(np.average(y >= 2, weights=w)),
            "aviso_n_pequeno": bool(len(s) < 500 or (y >= 2).sum() < 100 or (y == 3).sum() < 30)}


def estrato(codigo, c, esquema, nombre, s, p, p_v1, n_train=None):
    m, base = Medidor(c["y"], p, s), Medidor(c["y"], p_v1, s)
    out = {"modelo": codigo, "esquema": esquema, "estrato": nombre, **descr(c, s), **fila_metricas(m, c["w"], c["boots"]),
           **fila_delta(m, base, c["w"], c["boots"])}
    v1 = base(c["w"])
    out.update({"v1_f1_macro": v1[0], "v1_auc_macro_ovr": v1[1], "v1_auc_modsev": v1[3]})
    if n_train is not None:
        out["n_entrenamiento"] = int(n_train)
    return out


def correr(codigo):
    pendientes = [e for e in ESQUEMAS if leer_parte(f"s1_{codigo}_{e}") is None]
    if not pendientes:
        registrar(f"{codigo}: todo hecho")
        return
    c = contexto(codigo)
    todo = np.arange(len(c["y"]))
    t0 = time.time()
    p_v1 = predecir(codigo, c, kfold(c, c["g"]), "V1")
    for esq in pendientes:
        t1 = time.time()
        filas = []
        if esq == "V1":
            filas.append(estrato(codigo, c, esq, "agregado", todo, p_v1, p_v1))
            for col in ("area", "region_natural"):
                for v in sorted(c["dev"][col].unique()):
                    s = np.flatnonzero((c["dev"][col] == v).to_numpy())
                    filas.append(estrato(codigo, c, esq, f"{col}={v}", s, p_v1, p_v1))
        elif esq == "V1c":
            p = predecir(codigo, c, kfold(c, c["cong"]), esq)
            filas.append(estrato(codigo, c, esq, "agregado", todo, p, p_v1))
        elif esq in ("V2_lodo", "V2_macro"):
            parts = particiones_lodo(c["dev"]) if esq == "V2_lodo" else particiones_macroregion(c["dev"])
            p = predecir(codigo, c, parts, esq)
            filas.append(estrato(codigo, c, esq, "agregado", todo, p, p_v1))
            for pa in parts:
                filas.append(estrato(codigo, c, esq, pa.estrato, pa[1], p, p_v1, len(pa[0])))
        elif esq == "V3":
            parts = particiones_area(c["dev"])
            p = predecir(codigo, c, [x for x in parts if not x.transferencia], "V3 pliegues")
            filas.append(estrato(codigo, c, esq, "agregado", todo, p, p_v1))
            area = c["dev"]["area"].astype(str).to_numpy()
            for a in ("U", "R"):
                filas.append(estrato(codigo, c, esq, f"area={a}", np.flatnonzero(area == a), p, p_v1))
            for pa in [x for x in parts if x.transferencia]:
                pt = predecir(codigo, c, [pa], pa.estrato)
                filas.append(estrato(codigo, c, esq, pa.estrato, pa[1], pt, p_v1, len(pa[0])))
        else:                                                      # temporal: meses de entrevista de 2025
            mes = c["dev"]["mes"].astype(int).to_numpy()
            cortes = [("ene-mar -> abr-jun", 3, (4, 6)), ("ene-jun -> jul-sep", 6, (7, 9)),
                      ("ene-sep -> oct-dic", 9, (10, 12)), ("ene-jun -> jul-dic", 6, (7, 12)),
                      ("ene-ago -> sep-dic", 8, (9, 12)), ("ene-mar -> jul-sep", 3, (7, 9)),
                      ("ene-mar -> oct-dic", 3, (10, 12))]
            modelos_entrenados = {}
            for nombre, fin, (a, b) in cortes:
                tr = np.flatnonzero(mes <= fin)
                te = np.flatnonzero((mes >= a) & (mes <= b))
                if fin not in modelos_entrenados:                  # un solo ajuste por corte de entrenamiento
                    modelos_entrenados[fin] = predecir(codigo, c, [(tr, np.flatnonzero(mes > fin))], f"temporal <= {fin}")
                filas.append(estrato(codigo, c, esq, nombre, te, modelos_entrenados[fin], p_v1, len(tr)))
        guardar_parte(f"s1_{codigo}_{esq}", {"filas": filas, "segundos": time.time() - t1, **memoria_gb()})
        registrar(f"== {codigo} {esq} guardado ({time.time() - t1:.0f} s; total {time.time() - t0:.0f} s) {memoria_gb()}")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        correr(m)
