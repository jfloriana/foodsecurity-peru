"""S2: ablación por dominio e imputación para M1, M4 y M5 (mismas variantes y criterio que a_sensibilidad.a7d).

Entrena en Desarrollo y mide en Validación; IC bootstrap estratificado pareado (500), como en la primera ronda.
Uso: python -I -X utf8 analisis_posthoc/a2_ablacion.py M1 [M4 M5]. Reanudable por variante.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from sklearn.experimental import enable_iterative_imputer  # noqa: F401,E402
from sklearn.impute import IterativeImputer, SimpleImputer  # noqa: E402

from a2_comun import dev_val, guardar_parte, leer_parte, memoria_gb, registrar  # noqa: E402
from a_sensibilidad import NOM, _comparar, _entrenar, _metricas  # noqa: E402
from comun import DOMINIOS, indices_boot, pred, resultado  # noqa: E402


def variantes(num, cat):
    out = [("ablacion", f"sin {d}", [v for v in num if v not in vs], [v for v in cat if v not in vs], None)
           for d, vs in DOMINIOS.items()]
    out += [("ablacion", f"solo {d}", [v for v in num if v in vs], [v for v in cat if v in vs], None)
            for d, vs in DOMINIOS.items()]
    out.append(("ablacion", "sin departamento", num, [v for v in cat if v != "departamento"], None))
    out.append(("ablacion", "sin sexo del jefe", num, [v for v in cat if v != "sexo_jefe"], None))
    for nom, cambio in {
        "media (numéricas)": {"pre__num__imputador": SimpleImputer(strategy="mean")},
        "constante -1 + indicador": {"pre__num__imputador": SimpleImputer(strategy="constant", fill_value=-1, add_indicator=True),
                                     "pre__cat__imputador": SimpleImputer(strategy="constant", fill_value="faltante")},
        "mediana + indicador": {"pre__num__imputador": SimpleImputer(strategy="median", add_indicator=True)},
        "iterativa (numéricas)": {"pre__num__imputador": IterativeImputer(max_iter=10, random_state=42)},
    }.items():
        out.append(("imputacion", nom, num, cat, cambio))
    out.append(("imputacion", "excluir asistencia_escolar (61 % faltante)",
                [v for v in num if v != "asistencia_escolar"], cat, None))
    return out


def correr(m):
    r = resultado(m)
    num, cat = r["features_num"], r["features_cat"]
    lista = variantes(num, cat)
    hecho = leer_parte(f"s2_abl_{m}") or {"filas": []}
    ya = {(f["tipo"], f["variante"]) for f in hecho["filas"]}
    if all((t, n) in ya for t, n, *_ in lista):
        registrar(f"{m}: ablación completa")
        return
    dev, val = dev_val()
    y, w = val["fies_nivel"].to_numpy().astype(int), val["factor_expansion"].to_numpy(float)
    t0 = time.time()
    base = _entrenar(m, dev, val, num, cat)
    guardada = pred("val", m)["proba"]
    hecho["reproduccion_base"] = {"max_dif_probabilidad_vs_guardada": float(np.abs(base - guardada).max()),
                                  "f1_reentrenado": _metricas(y, base, w)[0], "f1_guardado": _metricas(y, guardada, w)[0],
                                  "auc_reentrenado": _metricas(y, base, w)[1], "auc_guardado": _metricas(y, guardada, w)[1],
                                  "segundos": time.time() - t0}
    registrar(f"{m} reproducción {hecho['reproduccion_base']}")
    boots = list(indices_boot(y, 500))
    fb = _metricas(y, base, w)
    hecho["base"] = {"modelo": m, "variante": "completo", "n_variables": len(num) + len(cat),
                     **{n: fb[j] for j, n in enumerate(NOM)}}
    for tipo, nom, n2, c2, pre in lista:
        if (tipo, nom) in ya:
            continue
        t1 = time.time()
        p = _entrenar(m, dev, val, n2, c2, ajustar_pre=pre)
        hecho["filas"].append({"modelo": m, "tipo": tipo, "variante": nom, "n_variables": len(n2) + len(c2),
                               **_comparar(y, w, base, p, boots), "segundos": time.time() - t1})
        hecho.update(memoria_gb())
        guardar_parte(f"s2_abl_{m}", hecho)
        registrar(f"{m} {nom}: dF1 {hecho['filas'][-1]['delta_f1_macro']:+.4f} dAUC {hecho['filas'][-1]['delta_auc_macro_ovr']:+.4f} "
                  f"({time.time() - t1:.0f} s)")


if __name__ == "__main__":
    for m in sys.argv[1:]:
        correr(m)
