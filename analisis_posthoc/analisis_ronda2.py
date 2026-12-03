"""Segunda ronda de análisis post hoc. Uso:  python -I -X utf8 analisis_posthoc/analisis_ronda2.py [bloques...]

Bloques: s1 (esquemas interno-externos M1-M5), deriva, s2 (ablación M1, M4, M5), s3 (indicadores M1-M3), s4 (Rasch),
s5 (pobreza), reunir. Sin argumentos ejecuta todo. Cada modelo corre en un proceso propio (un modelo a la vez) y los
agregados parciales quedan en partes_r2/ para reanudar. Requiere haber ejecutado antes analisis_revision.py (a07d).
La revisión de literatura y la del equipo de cómputo fueron documentales y no tienen script.
Las salidas se escriben en analisis_posthoc/salida/ (o FSAI_REV_SALIDA).
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
PLAN = {
    "s5": [("a2_pobreza.py", [])],
    "s4": [("a2_rasch.py", [])],
    "deriva": [("a2_deriva.py", [])],
    "s2": [("a2_ablacion.py", [m]) for m in ("M1", "M4", "M5")],
    "s1": [("a2_externa.py", [m]) for m in ("M1", "M2", "M3", "M4", "M5")],
    "s3": [("a2_territorio.py", [m]) for m in ("M1", "M2", "M3")]
          + [("a2_lodo_terr.py", [m]) for m in ("M1", "M2", "M3")],
    "reunir": [("a2_consolidar.py", [])],
}


def main(bloques):
    for b in bloques or list(PLAN):
        for script, args in PLAN[b]:
            t0 = time.time()
            print(f"=== {b}: {script} {' '.join(args)}", flush=True)
            subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(AQUI / script), *args], check=True)
            print(f"=== {script} {' '.join(args)} listo en {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
