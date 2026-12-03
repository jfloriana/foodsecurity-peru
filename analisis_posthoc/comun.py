"""Utilidades comunes de los analisis POST HOC (solo lectura de datos; en disco solo agregados).

Rutas relativas a la raiz del repositorio, sobreescribibles con variables de entorno:
FSAI_DIR_DATOS_PUBLICOS, FSAI_REV_DATOS (parquet analitico), FSAI_REV_CORRIDA (corrida principal),
FSAI_REV_CLASICO (corrida del flujo clasico), FSAI_REV_CMP (comparacion territorial) y FSAI_REV_SALIDA.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True                      # no dejar __pycache__
os.environ.setdefault("FSAI_N_HILOS", "3")
os.environ.setdefault("OMP_NUM_THREADS", "3")

CODIGO = Path(__file__).resolve().parent
RAIZ = CODIGO.parent                                # raiz del repositorio
sys.path.insert(0, str(RAIZ / "foodsecurity_ai"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _ruta(variable: str, defecto: Path) -> Path:
    return Path(os.getenv(variable) or defecto)


DATOS_PUBLICOS = _ruta("FSAI_DIR_DATOS_PUBLICOS", RAIZ / "datos_publicos")              # ignorado por git
PARQUET = _ruta("FSAI_REV_DATOS", DATOS_PUBLICOS / "procesado" / "enaho_analitico.parquet")
CORRIDA = _ruta("FSAI_REV_CORRIDA", RAIZ / "foodsecurity_ai" / "artifacts" / "fases" / "cv_anidada_real")
CLASICO = _ruta("FSAI_REV_CLASICO", RAIZ / "foodsecurity_ai" / "artifacts" / "run_clasico")
DICCIONARIOS = DATOS_PUBLICOS / "enaho" / "2025" / "extraido"
RESUMEN = RAIZ / "resultados_agregados" / "cv_anidada_real"
ANALISIS = RESUMEN / "analisis"
CMP = _ruta("FSAI_REV_CMP", RAIZ / "artifacts_experimentos" / "fases" / "cmp_terr30")

AQUI = _ruta("FSAI_REV_SALIDA", CODIGO / "salida")   # carpeta de salidas (ignorada por git)
TABLAS = AQUI / "tablas"
FIGURAS = AQUI / "figuras"
SALIDA = AQUI / "resultados_revision.json"
TABLAS.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

MODELOS = ["M1", "M2", "M3", "M4", "M5"]
NOMBRE_M = {"M1": "M1 Reg. logística", "M2": "M2 Bosque aleatorio", "M3": "M3 CatBoost",
            "M4": "M4 Stacking", "M5": "M5 Autoencoder+XGBoost", "M6": "M6 HistGradientBoosting"}
CLASES = [0, 1, 2, 3]
NOMBRE_C = {0: "Seguridad", 1: "Leve", 2: "Moderada", 3: "Severa"}
N_BOOT = 1000
SEMILLA = 42
AZUL, NARANJA, GRIS, VERDE, MORADO = "#0072B2", "#D55E00", "#555555", "#009E73", "#CC79A7"
COLORES_M = {"M1": AZUL, "M2": NARANJA, "M3": VERDE, "M4": MORADO, "M5": GRIS}

DOMINIOS = {
    "Económico y laboral": ["ingreso_pc", "gasto_pc", "gasto_alim_pc", "share_alimentario", "pobreza_monetaria",
                            "n_ocupados", "desempleo", "dependencia_economica", "informalidad"],
    "Vivienda": ["agua_potable", "saneamiento", "hacinamiento", "tipo_vivienda", "material_vivienda"],
    "Composición del hogar": ["n_miembros", "n_menores5", "n_menores18", "n_adultos_mayores", "asistencia_escolar"],
    "Jefe del hogar": ["edad_jefe", "sexo_jefe", "nivel_educ_jefe"],
    "Territorio": ["departamento", "area", "region_natural"],
}
DOMINIO_DE = {v: d for d, vs in DOMINIOS.items() for v in vs}


# ------------------------------------------------------------------ carga
_DF = None


def datos() -> pd.DataFrame:
    """Parquet analitico completo (solo en memoria; nunca se escribe en el proyecto)."""
    global _DF
    if _DF is None:
        _DF = pd.read_parquet(PARQUET)
    return _DF


def particion():
    from fsai.splits import cargar_particion
    df = datos()
    df = df[df["fies_nivel"].notna()].reset_index(drop=True)
    part, carga = cargar_particion(df, CORRIDA / "particion.json")      # verifica la huella
    return df, part, carga


def resultado(codigo: str, escenario: str = "socio", base: Path | None = None) -> dict:
    return json.loads(((base or CORRIDA) / f"resultado_{escenario}_{codigo}.json").read_text(encoding="utf-8"))


def pred(particion_: str, codigo: str, escenario: str = "socio") -> dict:
    with np.load(CORRIDA / f"pred_{particion_}_{escenario}_{codigo}.npz", allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out["y"] = out["y"].astype(int)
    return out


def prueba_alineada():
    """(df de prueba en el orden de las predicciones, {modelo: proba}, y, w). Comprueba que uid/y/w coincidan."""
    df, part, _ = particion()
    te = df.iloc[part["prueba"]].reset_index(drop=True)
    P = {}
    for m in MODELOS:
        z = pred("prueba", m)
        if not (np.array_equal(z["uid"], te["hogar_uid"].to_numpy().astype(str))
                and np.array_equal(z["y"], te["fies_nivel"].to_numpy().astype(int))
                and np.allclose(z["w"], te["factor_expansion"].to_numpy())):
            raise AssertionError(f"pred_prueba {m} no está alineada con la partición")
        P[m] = z["proba"].astype(float)
    return te, P, te["fies_nivel"].to_numpy().astype(int), te["factor_expansion"].to_numpy(float)


# ------------------------------------------------------------------ metricas ponderadas rapidas
class Binaria:
    """AUC y AP ponderados con puntaje pre-ordenado (iguales a sklearn); sirve para re-ponderar en bootstrap."""

    def __init__(self, positivo: np.ndarray, score: np.ndarray):
        _, g = np.unique(np.asarray(score, float), return_inverse=True)       # grupos en orden ascendente
        self.g, self.k = g.ravel(), int(g.max()) + 1
        self.pos = np.asarray(positivo, bool)

    def _sumas(self, w):
        return (np.bincount(self.g, w * self.pos, minlength=self.k), np.bincount(self.g, w * ~self.pos, minlength=self.k))

    def auc(self, w) -> float:
        p, n = self._sumas(w)
        P, N = p.sum(), n.sum()
        if P <= 0 or N <= 0:
            return float("nan")
        return float((p * (np.cumsum(n) - 0.5 * n)).sum() / (P * N))

    def ap(self, w) -> float:
        p, n = self._sumas(w)
        p, n = p[::-1], n[::-1]                                              # umbrales descendentes
        P = p.sum()
        if P <= 0:
            return float("nan")
        tp, tot = np.cumsum(p), np.cumsum(p + n)
        prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
        return float((p * prec).sum() / P)


def confusion(y, pred_, w) -> np.ndarray:
    return np.bincount(y * 4 + pred_, weights=w, minlength=16).reshape(4, 4)


def _div(a, b):
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, float)), where=np.asarray(b) != 0)


def desde_confusion(cm: np.ndarray) -> dict:
    tp = np.diag(cm)
    real, hat, n = cm.sum(1), cm.sum(0), cm.sum()
    prec, rec = _div(tp, hat), _div(tp, real)
    f1 = _div(2 * prec * rec, prec + rec)
    den = np.sqrt((n ** 2 - (hat ** 2).sum()) * (n ** 2 - (real ** 2).sum()))
    mcc = float((tp.sum() * n - (real * hat).sum()) / den) if den > 0 else 0.0
    return {"precision": prec, "sensibilidad": rec, "f1": f1, "f1_macro": float(f1.mean()),
            "exactitud": float(tp.sum() / n), "exactitud_balanceada": float(rec[real > 0].mean()), "mcc": mcc}


def ece_binario(p, acierto, w, n_bins: int = 15) -> float:
    """ECE con bins de igual ancho; ``p`` = probabilidad predicha, ``acierto`` = 0/1 observado."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    a = np.bincount(b, w * acierto, minlength=n_bins)
    c = np.bincount(b, w * p, minlength=n_bins)
    return float(np.abs(a - c).sum() / w.sum())


def indices_boot(y: np.ndarray, n_boot: int = N_BOOT, semilla: int = SEMILLA):
    """Genera multiplicidades (conteos) de un bootstrap estratificado por clase: equivalente a remuestrear filas."""
    rng = np.random.default_rng(semilla)
    por_clase = [np.flatnonzero(y == c) for c in np.unique(y)]
    n = len(y)
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in por_clase])
        yield np.bincount(idx, minlength=n).astype(float)


def ic(reps, alpha: float = 0.05):
    r = np.asarray(reps, float)
    if np.isfinite(r).sum() < 10:
        return float("nan"), float("nan")
    lo, hi = np.nanpercentile(r, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ic_sesgo(reps, punto: float):
    """IC percentil desplazado por el sesgo bootstrap (para ECE, sesgado al alza); truncado en 0."""
    r = np.asarray(reps, float)
    d = float(np.nanmedian(r) - punto)
    lo, hi = ic(r)
    return max(0.0, lo - d), max(0.0, hi - d)


def p_boot(difs) -> float:
    """p bilateral aproximado por bootstrap: 2 * min(P(d<=0), P(d>=0))."""
    d = np.asarray(difs, float)
    d = d[np.isfinite(d)]
    return float(min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1)))


# ------------------------------------------------------------------ salidas
def _limpiar(o):
    if isinstance(o, dict):
        return {str(k): _limpiar(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_limpiar(v) for v in o]
    if isinstance(o, np.ndarray):
        return _limpiar(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else round(float(o), 6)
    return o


def guardar(clave: str, contenido) -> None:
    """Inserta una sección en resultados_revision.json (con candado para ejecuciones simultáneas)."""
    import time
    candado = AQUI / ".resultados.lock"
    for _ in range(600):
        try:
            fd = os.open(candado, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            time.sleep(0.5)
    else:
        raise TimeoutError("candado de resultados ocupado")
    try:
        d = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else {
            "_nota": "Análisis POST HOC realizados tras la revisión. Prueba usada solo para describir modelos ya fijados."}
        d[clave] = _limpiar(contenido)
        tmp = SALIDA.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, SALIDA)
    finally:
        os.close(fd)
        os.unlink(candado)


def tabla(nombre: str, filas) -> pd.DataFrame:
    t = filas if isinstance(filas, pd.DataFrame) else pd.DataFrame(filas)
    t.to_csv(TABLAS / f"{nombre}.csv", index=False, encoding="utf-8", float_format="%.6g")
    return t


def estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    nombres = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = "Times New Roman" if "Times New Roman" in nombres else "DejaVu Serif"
    plt.rcParams["font.size"] = 8
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["legend.frameon"] = False
    return plt


def pf(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def coma(ax, ejes: str = "xy", d: int = 2):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: pf(v, d))
    if "x" in ejes:
        ax.xaxis.set_major_formatter(f)
    if "y" in ejes:
        ax.yaxis.set_major_formatter(f)


def guardar_figura(fig, nombre: str):
    fig.savefig(FIGURAS / f"{nombre}.png", dpi=300, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
