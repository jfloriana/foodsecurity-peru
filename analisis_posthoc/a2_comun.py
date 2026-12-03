"""Utilidades de la SEGUNDA RONDA de análisis post hoc (reutiliza comun.py y a_sensibilidad.py).

Solo Desarrollo/Validación para reentrenar (hiperparámetros guardados, sin Optuna). Las probabilidades por hogar viven
únicamente en memoria: en disco solo quedan agregados (partes_r2/*.json, tablas/r2_*.csv).
"""
from __future__ import annotations

import gc
import json
import os
import time

import numpy as np

from comun import (AQUI, N_BOOT, SEMILLA, Binaria, _limpiar, confusion, desde_confusion, ic, particion, resultado)
from fsai.models import ajustar_pipeline, construir_pipeline, predecir_proba

PARTES = AQUI / "partes_r2"
PARTES.mkdir(exist_ok=True)
NOMBRES = ["f1_macro", "auc_macro_ovr", "auc_severa", "auc_modsev", "sensibilidad_severa", "brier"]
B = N_BOOT // 2                                                   # 500 réplicas


def dev_val():
    df, part, _ = particion()
    return df.iloc[part["desarrollo"]].reset_index(drop=True), df.iloc[part["validacion"]].reset_index(drop=True)


class Medidor:
    """Métricas ponderadas de (y, proba) re-ponderables (órdenes precalculados para el bootstrap)."""

    def __init__(self, y, p, idx=None):
        idx = np.arange(len(y)) if idx is None else np.asarray(idx)
        self.idx, self.y, self.p = idx, y[idx], p[idx]
        self.hat = self.p.argmax(1)
        self.bin = [Binaria(self.y == c, self.p[:, c]) for c in range(4)]
        self.ms = Binaria(self.y >= 2, self.p[:, 2] + self.p[:, 3])
        self.br = ((self.p - np.eye(4)[self.y]) ** 2).sum(1)

    def __call__(self, w_total) -> np.ndarray:
        w = w_total[self.idx]
        if w.sum() <= 0:
            return np.full(len(NOMBRES), np.nan)
        r = desde_confusion(confusion(self.y, self.hat, w))
        aucs = [b.auc(w) for b in self.bin]
        return np.array([r["f1_macro"], float(np.mean(aucs)), aucs[3], self.ms.auc(w), r["sensibilidad"][3],
                         float(np.average(self.br, weights=w))])


def boots_conglomerado(conglome, n=B, semilla=SEMILLA) -> list[np.ndarray]:
    """Multiplicidades por fila de un bootstrap de conglomerados completos."""
    _, c = np.unique(np.asarray(conglome).astype(str), return_inverse=True)
    nc = c.max() + 1
    rng = np.random.default_rng(semilla)
    return [np.bincount(rng.integers(0, nc, nc), minlength=nc)[c].astype(float) for _ in range(n)]


def fila_metricas(m: Medidor, w, boots) -> dict:
    punto = m(w)
    reps = np.array([m(w * b) for b in boots])
    out = {}
    for j, n in enumerate(NOMBRES):
        lo, hi = ic(reps[:, j])
        out.update({n: punto[j], f"{n}_ic_inf": lo, f"{n}_ic_sup": hi})
    return out


def fila_delta(alt: Medidor, base: Medidor, w, boots, prefijo="delta_") -> dict:
    punto = alt(w) - base(w)
    reps = np.array([alt(w * b) - base(w * b) for b in boots])
    out = {}
    for j, n in enumerate(NOMBRES):
        lo, hi = ic(reps[:, j])
        out.update({f"{prefijo}{n}": punto[j], f"{prefijo}{n}_ic_inf": lo, f"{prefijo}{n}_ic_sup": hi})
    return out


def entrenar_predecir(codigo, X, y, grupos, tr, te, hiper=None, num=None, cat=None, pre=None):
    r = resultado(codigo)
    pipe = construir_pipeline(codigo, dict(hiper or r["final"]["hiperparametros"]), num or r["features_num"],
                              cat or r["features_cat"])
    if pre:
        pipe.set_params(**pre)
    ajustar_pipeline(pipe, X.iloc[tr], y[tr], None, grupos[tr])
    p = predecir_proba(pipe, X.iloc[te])
    del pipe
    gc.collect()
    return p


def leer_parte(nombre: str):
    ruta = PARTES / f"{nombre}.json"
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else None


def guardar_parte(nombre: str, contenido) -> None:
    tmp = PARTES / f"{nombre}.tmp"
    tmp.write_text(json.dumps(_limpiar(contenido), ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, PARTES / f"{nombre}.json")


def registrar(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def memoria_gb() -> dict:
    """Memoria máxima del proceso (Windows: peak working set)."""
    try:
        import psutil
        i = psutil.Process().memory_info()
        return {"pico_gb": round(getattr(i, "peak_wset", i.rss) / 2**30, 2)}
    except Exception:                                              # psutil es opcional
        return {}
