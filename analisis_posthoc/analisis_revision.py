"""Análisis post hoc de la revisión. Uso:  python -I -B analisis_posthoc/analisis_revision.py [ids...]

Sin argumentos ejecuta todo (incluye reentrenamientos de sensibilidad en Desarrollo: ids 7 y 8, del orden de decenas de
minutos). Ids: 0 1 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17  (el 2 va dentro del 1). La 0 (reproducción) siempre se ejecuta antes.
"""
import importlib
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import comun  # noqa: E402,F401  (fija hilos y rutas antes de importar fsai)

MODULOS = {"a_prueba": ["0", "1", "3", "4", "5", "6", "11", "12"], "a_sensibilidad": ["7", "8"],
           "a_otros": ["9", "10", "13", "14", "15", "16", "17"]}
ORDEN = ["0", "1", "3", "4", "5", "6", "11", "12", "13", "14", "15", "16", "7", "8", "9", "10", "17"]


def main(ids):
    ids = ids or ORDEN
    if "0" not in ids:
        ids = ["0", *ids]
    for i in ids:
        mod = next(m for m, v in MODULOS.items() if i in v)
        t0 = time.time()
        print(f"=== análisis {i} ({mod})", flush=True)
        importlib.import_module(mod).TODOS[i]()
        print(f"=== análisis {i} listo en {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
