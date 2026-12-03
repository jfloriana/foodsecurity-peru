"""S4: Rasch equiparado a la escala global FIES de la FAO (descriptivo, ENAHO 2025 completa).

Fuente primaria de las constantes y del algoritmo: paquete R RM.weights 2.0 (CRAN, 2018-04-20), funciones ``equating.fun``
(R/equating.fun.r) y ``RM.w`` (R/RM.w.R); https://cran.r-project.org/src/contrib/RM.weights_2.0.tar.gz
(sha256 a6da92713f4ab27244810a2020d7201dd8538d3b794abd21941274cedff9c1af). Aquí se TRANSCRIBE el algoritmo en Python
(no hay R en este equipo): estándar global 2014-2016, tolerancia 0,35, máximo 3 ítems únicos, umbrales = ítems 5 y 8,
severidad por puntaje con extremos 0,5 y 7,5, error de los extremos = el del puntaje 0,5, puntaje 0 con probabilidad 0.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import expit  # noqa: E402
from scipy.stats import norm  # noqa: E402

from a2_comun import guardar_parte, registrar  # noqa: E402
from comun import datos, ic  # noqa: E402
from rasch import ajustar  # noqa: E402

# Orden FIES = orden de P130_1..P130_8 (diccionario ENAHO 2025, módulo 2082)
ITEMS = ["WORRIED", "HEALTHY", "FEWFOOD", "SKIPPED", "ATELESS", "RUNOUT", "HUNGRY", "WHLDAY"]
GLOBAL = np.array([-1.2230564, -0.8471210, -1.1056616, 0.3509848, -0.3117999, 0.5065051, 0.7546138, 1.8755353])
UMBRALES = GLOBAL[[4, 7]]                      # moderada o grave (ATELESS), grave (WHLDAY)


def equiparar(b: np.ndarray, tol: float = 0.35, maxuniq: int = 3, iterativo: bool = True,
              excluir: tuple[int, ...] = ()) -> dict:
    """Transcripción de equating.fun (spec.com1 = spec.com2 = 1:8)."""
    comun_, comun2 = np.ones(8, bool), np.ones(8, bool)
    b_st = (b - b.mean()) / b.std(ddof=1) * GLOBAL.std(ddof=1) + GLOBAL.mean()
    if iterativo:
        a = 1
        while a <= 8:
            antes = comun_.copy()
            dif = np.abs(b_st - GLOBAL)
            w = np.argsort(-dif, kind="stable")[a - 1]
            comun_[w] = comun2[w] = not (dif[w] >= tol)
            escala = GLOBAL[comun2].std(ddof=1) / b_st[comun_].std(ddof=1)
            b_st = GLOBAL[comun2].mean() - b_st[comun_].mean() * escala + b_st * escala
            if np.array_equal(antes, comun_) or (~comun_).sum() > maxuniq:
                break
            a += 1
    else:
        comun_[list(excluir)] = comun2[list(excluir)] = False
    escala = GLOBAL[comun2].std(ddof=1) / b[comun_].std(ddof=1)
    desplaz = GLOBAL[comun2].mean() - b[comun_].mean() * escala
    b_g = desplaz + escala * b
    return {"escala": float(escala), "desplazamiento": float(desplaz), "comunes": comun_,
            "b_global": b_g, "dif_abs": np.abs(b_g - GLOBAL),
            "correlacion_comunes": float(np.corrcoef(GLOBAL[comun_], b_g[comun_])[0, 1]),
            "umbrales_metrica_pais": (UMBRALES - desplaz) / escala}


def personas(b: np.ndarray):
    """Severidad y error por puntaje 0..8 como RM.w (d = 0,5 y 7,5; se.control = TRUE)."""
    th = np.array([brentq(lambda t: expit(t - b).sum() - r, -40, 40) for r in (0.5, 1, 2, 3, 4, 5, 6, 7, 7.5)])
    p = expit(th[:, None] - b[None, :])
    se = 1 / np.sqrt((p * (1 - p)).sum(1))
    se[8] = se[0]
    return th, se


def prevalencia(b: np.ndarray, eq: dict, f_r: np.ndarray):
    th, se = personas(b)
    prob = 1 - norm.cdf(eq["umbrales_metrica_pais"][None, :], th[:, None], se[:, None])
    prob[0] = 0.0
    return (prob * f_r[:, None]).sum(0), prob, th, se


def distribucion(raw, w):
    f = np.bincount(raw, w, minlength=9)
    return f / f.sum()


def verificar_con_ejemplo_fao() -> dict:
    """Ejemplo resuelto del curso FAO «SDG Indicator 2.1.2», lección 4, p. 11 (HUNGRY único; umbrales -0,62448 y 2,93216)."""
    b = np.array([-2.24631, -1.48594, -1.68542, 0.35460, -0.51598, 0.47733, 0.0, 3.05227])
    b[6] = -b.sum()                                  # la tabla omite HUNGRY: severidades CML centradas en suma cero
    e = equiparar(b)
    assert list(np.flatnonzero(~e["comunes"])) == [6], e["comunes"]
    assert np.allclose(e["umbrales_metrica_pais"], [-0.62448, 2.93216], atol=5e-5), e["umbrales_metrica_pais"]
    return {"fuente": "https://elearning.fao.org/pluginfile.php/491591/mod_scorm/content/5/story_content/external_files/SDG2.1.2_lesson4.pdf",
            "umbrales_obtenidos": e["umbrales_metrica_pais"], "umbrales_publicados": [-0.62448, 2.93216], "item_unico": "HUNGRY"}


def correr():
    t0 = time.time()
    prueba = verificar_con_ejemplo_fao()
    df = datos()
    df = df[df["fies_nivel"].notna()].reset_index(drop=True)
    X = df[[f"fies_q{i}" for i in range(1, 9)]].to_numpy(float)
    assert np.isfinite(X).all() and set(np.unique(X)) <= {0.0, 1.0}
    raw = X.sum(1).astype(int)
    w = df["factor_expansion"].to_numpy(float)
    wp = w * df["n_miembros"].to_numpy(float)
    r = ajustar(X, w)
    b = r["severidad"]
    res = {"verificacion_ejemplo_fao": prueba, "n_hogares": len(df), "severidad_pais": b, "fraccion_ponderada_si": (w[:, None] * X).sum(0) / w.sum()}

    escenarios = {"FAO (tolerancia 0,35; máx. 3 únicos)": dict(),
                  "tolerancia 0,50": dict(tol=0.50), "tolerancia 0,25": dict(tol=0.25),
                  "los 8 ítems como comunes": dict(iterativo=False)}
    filas = []
    for nombre, kw in escenarios.items():
        eq = equiparar(b, **kw)
        for unidad, peso in (("hogares", w), ("personas (factor x miembros)", wp)):
            pr, *_ = prevalencia(b, eq, distribucion(raw, peso))
            filas.append({"escenario": nombre, "unidad": unidad, "prevalencia_modsev": pr[0], "prevalencia_grave": pr[1],
                          "n_items_comunes": int(eq["comunes"].sum()),
                          "items_unicos": " ".join(i for i, c in zip(ITEMS, eq["comunes"]) if not c) or "ninguno",
                          "correlacion_comunes": eq["correlacion_comunes"], "escala": eq["escala"],
                          "desplazamiento": eq["desplazamiento"], "umbral_modsev_pais": eq["umbrales_metrica_pais"][0],
                          "umbral_grave_pais": eq["umbrales_metrica_pais"][1]})
    res["escenarios"] = filas

    eq = equiparar(b)
    _, prob, th, se = prevalencia(b, eq, distribucion(raw, w))
    res["items"] = [{"item": ITEMS[i], "pregunta": f"P130_{i + 1}", "severidad_pais": b[i], "severidad_global_FAO": GLOBAL[i],
                     "severidad_pais_equiparada": eq["b_global"][i], "dif_abs": eq["dif_abs"][i],
                     "comun": bool(eq["comunes"][i])} for i in range(8)]
    res["puntajes"] = [{"puntaje": k, "theta_pais": th[k], "error": se[k], "theta_escala_global": eq["desplazamiento"] + eq["escala"] * th[k],
                        "prob_modsev": prob[k, 0], "prob_grave": prob[k, 1], "pct_hogares": distribucion(raw, w)[k]}
                       for k in range(9)]

    # grupos: misma equiparación nacional, distribución de puntajes del grupo
    grupos = {"nacional": np.ones(len(df), bool), "urbana": df["area"] == "U", "rural": df["area"] == "R",
              "pobre": df["pobreza_monetaria"] == 1, "no pobre": df["pobreza_monetaria"] == 0,
              "costa": df["region_natural"] == "costa", "sierra": df["region_natural"] == "sierra",
              "selva": df["region_natural"] == "selva"}
    grupos.update({f"departamento={d}": df["departamento"] == d for d in sorted(df["departamento"].unique())})
    res["grupos"] = []
    for nom, s in grupos.items():
        s = np.asarray(pd.Series(s).fillna(False), bool)
        fila = {"grupo": nom, "n": int(s.sum())}
        for suf, peso in (("hogares", w), ("personas", wp)):
            pr, *_ = prevalencia(b, eq, distribucion(raw[s], peso[s]))
            fila.update({f"fao_modsev_{suf}": pr[0], f"fao_grave_{suf}": pr[1],
                         f"corte_puntaje_4_{suf}": float(np.average(raw[s] >= 4, weights=peso[s])),
                         f"corte_puntaje_7_{suf}": float(np.average(raw[s] >= 7, weights=peso[s]))})
        res["grupos"].append(fila)

    # Cifras oficiales leídas en la nota de prensa del INEI (11-jun-2026), población (personas), %
    res["inei_oficial"] = {"url": "https://www.gob.pe/institucion/inei/noticias/1405139-inseguridad-alimentaria-afecto-al-30-5-de-la-poblacion-en-el-ano-2025",
                           "modsev": {"nacional": 30.5, "urbana": 29.3, "rural": 35.4, "departamento=loreto": 46.9,
                                      "departamento=puno": 43.4, "departamento=moquegua": 13.7, "departamento=ica": 20.1,
                                      "departamento=apurimac": 20.2, "departamento=ancash": 23.0, "departamento=arequipa": 23.9},
                           "grave": {"nacional": 3.4, "urbana": 3.5, "rural": 3.0}}

    # IC por bootstrap de conglomerados (se reajusta Rasch y se re-equipara en cada réplica)
    _, cong = np.unique(df["conglome"].astype(str).to_numpy(), return_inverse=True)
    nc = cong.max() + 1
    rng = np.random.default_rng(42)
    reps = []
    for i in range(300):
        m = np.bincount(rng.integers(0, nc, nc), minlength=nc)[cong]
        idx = np.repeat(np.arange(len(df)), m)
        bb = ajustar_b(X[idx], w[idx])
        e = equiparar(bb)
        h, *_ = prevalencia(bb, e, distribucion(raw[idx], w[idx]))
        p, *_ = prevalencia(bb, e, distribucion(raw[idx], wp[idx]))
        reps.append([h[0], h[1], p[0], p[1], int((~e["comunes"]).sum())])
        if i % 50 == 0:
            registrar(f"rasch réplica {i}")
    reps = np.array(reps)
    res["ic_bootstrap_conglomerado"] = {n: ic(reps[:, j]) for j, n in
                                        enumerate(["hogares_modsev", "hogares_grave", "personas_modsev", "personas_grave"])}
    res["replicas"] = len(reps)
    res["n_unicos_en_replicas"] = {int(k): int(v) for k, v in zip(*np.unique(reps[:, 4].astype(int), return_counts=True))}
    res["cortes_del_estudio"] = {u: {"puntaje>=4": float(np.average(raw >= 4, weights=p)),
                                     "puntaje>=7": float(np.average(raw >= 7, weights=p))}
                                 for u, p in (("hogares", w), ("personas", wp))}
    res["segundos"] = time.time() - t0
    guardar_parte("s4_rasch", res)
    for f in filas:
        registrar(f"{f['escenario']} | {f['unidad']}: mod+ {f['prevalencia_modsev']:.4f} grave {f['prevalencia_grave']:.4f} "
                  f"únicos {f['items_unicos']} r={f['correlacion_comunes']:.3f}")
    registrar(f"IC {res['ic_bootstrap_conglomerado']}  cortes {res['cortes_del_estudio']}  ({res['segundos']:.0f} s)")


def ajustar_b(X, w):
    """Solo severidades (CML ponderada, suma cero): evita errores estándar e infit en cada réplica."""
    from scipy.optimize import minimize
    from rasch import _nll_grad
    r = X.sum(1).astype(int)
    util = (r > 0) & (r < 8)
    wu = w[util] / w[util].mean()
    s = wu @ X[util]
    n_r = np.bincount(r[util], wu, minlength=9)
    esc = util.sum()

    def f(libre):
        b = np.append(libre, -libre.sum())
        nll, g = _nll_grad(b, s, n_r, 8)
        return nll / esc, (g[:-1] - g[-1]) / esc

    res = minimize(f, np.zeros(7), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 500})
    return np.append(res.x, -res.x.sum())


if __name__ == "__main__":
    correr()
