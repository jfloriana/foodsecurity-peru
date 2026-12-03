"""S5: comprobación agregada de POBREZA contra las líneas oficiales de la Sumaria 2025 (solo lectura).

Fuente metodológica leída: INEI (2026), Perú: Evolución de la pobreza monetaria, 2016-2025. Informe técnico.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from a2_comun import guardar_parte, registrar  # noqa: E402
from comun import DICCIONARIOS  # noqa: E402


def correr():
    ruta = DICCIONARIOS / "1031-Modulo34" / "Sumaria-2025.csv"
    cols = {"MIEPERHO", "GASHOG2D", "LINPE", "LINEA", "POBREZA", "FACTOR07"}
    s = pd.read_csv(ruta, sep=";", encoding="latin-1", usecols=lambda c: c in cols, dtype=str)
    s = s.apply(lambda c: pd.to_numeric(c.str.replace(",", "."), errors="coerce"))
    gpc = s["GASHOG2D"] / 12 / s["MIEPERHO"]
    pobre, extremo = s["POBREZA"].isin([1, 2]), s["POBREZA"] == 1
    w = s["FACTOR07"] * s["MIEPERHO"]
    res = {"n_hogares": len(s), "coincidencia_pobre": float(((gpc < s["LINEA"]) == pobre).mean()),
           "coincidencia_extremo": float(((gpc < s["LINPE"]) == extremo).mean()),
           "incidencia_personas": float(np.average(pobre, weights=w)),
           "incidencia_extrema_personas": float(np.average(extremo, weights=w)),
           "incidencia_hogares": float(np.average(pobre, weights=s["FACTOR07"])), "hogares_pobres_muestra": int(pobre.sum()),
           "linea_total_media_personas": float(np.average(s["LINEA"], weights=w)),
           "linea_extrema_media_personas": float(np.average(s["LINPE"], weights=w)),
           "oficial_inei": {"incidencia_pct": 25.7, "extrema_pct": 4.7, "linea_total_soles": 462, "linea_extrema_soles": 260},
           "fuente_inei": "https://www.gob.pe/institucion/inei/informes-publicaciones/8088591-peru-evolucion-de-la-pobreza-monetaria-2016-2025"}
    guardar_parte("s5_pobreza", res)
    registrar(str(res))


if __name__ == "__main__":
    correr()
