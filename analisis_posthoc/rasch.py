"""Modelo de Rasch dicotómico por máxima verosimilitud CONDICIONAL (CML) con numpy/scipy.

Severidades de ítems centradas en suma cero; los patrones extremos (puntaje 0 u 8) no aportan información.
Errores estándar: inversa de la información condicional (muestra aleatoria simple; NO consideran el diseño muestral).
Infit/outfit: residuos frente a la probabilidad de Rasch evaluada en el theta de máxima verosimilitud de cada puntaje 1..7.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit


def _esf(eps: np.ndarray) -> np.ndarray:
    """Funciones simétricas elementales gamma_0..gamma_k de ``eps``."""
    g = np.zeros(len(eps) + 1)
    g[0] = 1.0
    for i, e in enumerate(eps):
        g[1:i + 2] = g[1:i + 2] + e * g[0:i + 1]
    return g


def _nll_grad(b, s, n_r, k):
    eps = np.exp(-b)
    g = _esf(eps)
    nll = float((b * s).sum() + (n_r[1:k] * np.log(g[1:k])).sum())
    grad = s.copy()
    for i in range(k):
        gi = _esf(np.delete(eps, i))                       # gamma sin el ítem i (grado 0..k-1)
        grad[i] -= (n_r[1:k] * eps[i] * gi[0:k - 1] / g[1:k]).sum()
    return nll, grad


def ajustar(X: np.ndarray, w: np.ndarray | None = None) -> dict:
    """X (n x k) en {0,1}; w opcional (se normaliza a media 1 entre los casos no extremos: pseudo-verosimilitud)."""
    X = np.asarray(X, float)
    n, k = X.shape
    r = X.sum(1).astype(int)
    util = (r > 0) & (r < k)
    Xu, ru = X[util], r[util]
    wu = np.ones(len(ru)) if w is None else np.asarray(w, float)[util]
    wu = wu / wu.mean()
    s = (wu[:, None] * Xu).sum(0)
    n_r = np.bincount(ru, wu, minlength=k + 1)
    escala = len(ru)

    def f(libre):
        b = np.append(libre, -libre.sum())
        nll, g = _nll_grad(b, s, n_r, k)
        return nll / escala, (g[:-1] - g[-1]) / escala

    res = minimize(f, np.zeros(k - 1), jac=True, method="BFGS", options={"gtol": 1e-10, "maxiter": 500})
    b = np.append(res.x, -res.x.sum())
    h = 1e-5
    H = np.zeros((k - 1, k - 1))
    for i in range(k - 1):
        d = np.zeros(k - 1)
        d[i] = h
        H[:, i] = (f(res.x + d)[1] - f(res.x - d)[1]) / (2 * h) * escala
    V = np.linalg.inv((H + H.T) / 2)
    T = np.vstack([np.eye(k - 1), -np.ones(k - 1)])        # transforma parámetros libres a los k ítems
    ee = np.sqrt(np.diag(T @ V @ T.T))
    theta = {t: float(brentq(lambda th: expit(th - b).sum() - t, -30, 30)) for t in range(1, k)}
    ee_theta = {t: float(1 / np.sqrt((expit(theta[t] - b) * (1 - expit(theta[t] - b))).sum())) for t in range(1, k)}
    P = expit(np.array([theta[t] for t in ru])[:, None] - b[None, :])
    var = P * (1 - P)
    res2 = (Xu - P) ** 2
    outfit = (wu[:, None] * res2 / var).sum(0) / wu.sum()
    infit = (wu[:, None] * res2).sum(0) / (wu[:, None] * var).sum(0)
    z = (Xu - P) / np.sqrt(var)
    corr = np.corrcoef(z, rowvar=False)
    np.fill_diagonal(corr, np.nan)
    # fiabilidad de Rasch "plana": mismo peso a cada puntaje no extremo
    vt = np.var([theta[t] for t in theta])
    err = np.mean([ee_theta[t] ** 2 for t in ee_theta])
    return {"severidad": b, "ee": ee, "infit": infit, "outfit": outfit, "theta": theta, "ee_theta": ee_theta,
            "n_no_extremos": int(util.sum()), "n_total": n, "convergio": bool(res.success or np.abs(res.jac).max() < 1e-7),
            "max_corr_residuos": float(np.nanmax(corr)), "min_corr_residuos": float(np.nanmin(corr)),
            "fiabilidad_plana": float(vt / (vt + err))}


def verificar_con_simulacion(n: int = 40000, semilla: int = 42) -> dict:
    """Simula datos Rasch con severidades conocidas y comprueba recuperación, cobertura de los EE e infit/outfit ~ 1."""
    rng = np.random.default_rng(semilla)
    b = np.array([-1.8, -1.2, -0.7, -0.1, 0.2, 0.6, 1.1, 1.9])
    b = b - b.mean()
    theta = rng.normal(-0.5, 1.6, n)
    X = (rng.random((n, 8)) < expit(theta[:, None] - b)).astype(float)
    r = ajustar(X)
    z = (r["severidad"] - b) / r["ee"]
    out = {"n": n, "severidad_verdadera": b.tolist(), "severidad_estimada": r["severidad"].tolist(),
           "error_absoluto_max": float(np.abs(r["severidad"] - b).max()), "z_max_abs": float(np.abs(z).max()),
           "infit": r["infit"].tolist(), "outfit": r["outfit"].tolist()}
    assert out["error_absoluto_max"] < 0.07 and out["z_max_abs"] < 3.5, out
    assert np.all((r["infit"] > 0.85) & (r["infit"] < 1.15)), out
    return out
