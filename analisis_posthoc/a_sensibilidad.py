"""Análisis 7 (sensibilidad) y 8 (V1c). Entrena SOLO en Desarrollo con los hiperparámetros guardados (sin Optuna);
mide en Validación o en validación cruzada sobre Desarrollo. NUNCA lee la partición de Prueba (salvo el desglose
descriptivo "conglomerado visto/no visto", que usa predicciones ya guardadas).
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold

from comun import (AZUL, CLASICO, DOMINIOS, GRIS, N_BOOT, NARANJA, NOMBRE_M, Binaria, coma, confusion, datos, desde_confusion,
                   estilo, guardar, guardar_figura, ic, indices_boot, p_boot, particion, pred, resultado, tabla)
from fsai.fies import calcular_raw_score, clasificar_fies
from fsai.models import ajustar_pipeline, construir_pipeline, predecir_proba
from fsai.nested_cv import aplicar_calibrador, ic_t
from fsai.preprocessing import preparar_matriz
from fsai.splits import etiqueta_estrato
from fsai.umbrales import aplicar_multiplicadores, optimizar_multiplicadores
from fsai.metrics_weighted import predecir_con_umbral, umbral_clase_severa


def _dev_val():
    df, part, _ = particion()
    return df.iloc[part["desarrollo"]].reset_index(drop=True), df.iloc[part["validacion"]].reset_index(drop=True)


def _metricas(y, p, w):
    r = desde_confusion(confusion(y, p.argmax(1), w))
    aucs = [Binaria(y == c, p[:, c]).auc(w) for c in range(4)]
    return np.array([r["f1_macro"], float(np.mean(aucs)), aucs[3], r["sensibilidad"][3],
                     float(np.average(((p - np.eye(4)[y]) ** 2).sum(1), weights=w))])


NOM = ["f1_macro", "auc_macro_ovr", "auc_severa", "sensibilidad_severa", "brier"]


def _entrenar(codigo, dev, val, num, cat, y_dev=None, ajustar_pre=None):
    r = resultado(codigo)
    pipe = construir_pipeline(codigo, r["final"]["hiperparametros"], num, cat)
    if ajustar_pre:
        pipe.set_params(**ajustar_pre)
    y_dev = dev["fies_nivel"].to_numpy().astype(int) if y_dev is None else y_dev
    ajustar_pipeline(pipe, preparar_matriz(dev, num, cat), y_dev, None, dev["hogar_uid"].to_numpy())
    p = predecir_proba(pipe, preparar_matriz(val, num, cat))
    del pipe
    gc.collect()
    return p


def _comparar(y, w, base, alt, boots):
    d = np.array([_metricas(y, alt, w * c) - _metricas(y, base, w * c) for c in boots])
    m_alt, m_base = _metricas(y, alt, w), _metricas(y, base, w)
    out = {}
    for j, n in enumerate(NOM):
        lo, hi = ic(d[:, j])
        out.update({n: m_alt[j], f"delta_{n}": m_alt[j] - m_base[j], f"delta_{n}_ic_inf": lo, f"delta_{n}_ic_sup": hi})
    return out


# ------------------------------------------------------------------ 7a. esquemas clásicos guardados
def a7a_esquemas():
    ruta = CLASICO / "metricas.csv"
    m = pd.read_csv(ruta)
    s = m[(m["nivel"] != "bloque") & (m["escenario"] == "socio")
          & m["nombre"].isin(["f1_macro", "roc_auc_ovr", "recall_severa", "balanced_accuracy"])]
    cols = ["esquema", "codigo", "nivel", "estrato", "ponderada", "nombre", "valor", "ic_inf", "ic_sup"]
    tabla("a07a_esquemas_clasicos", s[cols])
    guardar("a07a_esquemas_V1_V2_V3", {
        "fuente": "corrida clásica guardada (metricas.csv); NO se reejecutó",
        "advertencia": "3 ensayos de Optuna por bloque; usa TODOS los hogares (sin Prueba bloqueada); no comparable en nivel "
                       "con la CV anidada; V1c y V2-LODO no se ejecutaron",
        "niveles": sorted(m["nivel"].astype(str).unique()),
        "filas": s[s["ponderada"].astype(bool) & (s["nivel"] == "agregado")][cols].to_dict("records"),
        "filas_por_estrato": s[s["ponderada"].astype(bool) & (s["nivel"] == "agregado_estrato")][cols].to_dict("records")})


# ------------------------------------------------------------------ 7b. umbrales FIES
CORTES = {"base 1-4-7": (1, 4, 7), "alt A 1-3-6": (1, 3, 6), "alt B 1-5-8": (1, 5, 8), "alt C 2-5-7": (2, 5, 7)}


def a7b_umbrales_fies():
    df = datos()
    df = df[df["fies_nivel"].notna()].reset_index(drop=True)
    raw = calcular_raw_score(df)
    assert (clasificar_fies(raw, {"leve": 1, "moderada": 4, "severa": 7}).astype(int) == df["fies_nivel"].astype(int)).all()
    w = df["factor_expansion"].to_numpy(float)
    areas = {"total": np.ones(len(df), bool), "urbana": (df["area"] == "U").to_numpy(), "rural": (df["area"] == "R").to_numpy(),
             "pobre": (df["pobreza_monetaria"] == 1).to_numpy(bool), "no_pobre": (df["pobreza_monetaria"] == 0).to_numpy(bool)}
    filas = []
    for nom, (a, b, c) in CORTES.items():
        niv = clasificar_fies(raw, {"leve": a, "moderada": b, "severa": c}).astype(int).to_numpy()
        for g, s in areas.items():
            fila = {"cortes": nom, "grupo": g, "n": int(s.sum())}
            for k, n in enumerate(["seguridad", "leve", "moderada", "severa"]):
                fila[f"pct_{n}"] = float(np.average(niv[s] == k, weights=w[s]))
            fila["prevalencia_modsev"] = float(np.average(niv[s] >= 2, weights=w[s]))
            fila["hogares_que_cambian_clase_vs_base"] = float(np.average(niv[s] != df["fies_nivel"].astype(int).to_numpy()[s], weights=w[s]))
            filas.append(fila)
    tabla("a07b_umbrales_fies_distribucion", filas)
    binarios = [{"corte_binario": f"puntaje >= {k}", "prevalencia_ponderada": float(np.average(raw >= k, weights=w)),
                 "prevalencia_sin_ponderar": float((raw >= k).mean())} for k in range(1, 9)]
    tabla("a07b_corte_binario", binarios)

    # reentrenamiento M2 en Desarrollo con cada juego de cortes, medido en Validación
    dev, val = _dev_val()
    r = resultado("M2")
    num, cat = r["features_num"], r["features_cat"]
    raw_dev, raw_val = calcular_raw_score(dev), calcular_raw_score(val)
    wv = val["factor_expansion"].to_numpy(float)
    modelos = []
    for nom, (a, b, c) in CORTES.items():
        u = {"leve": a, "moderada": b, "severa": c}
        yd = clasificar_fies(raw_dev, u).astype(int).to_numpy()
        yv = clasificar_fies(raw_val, u).astype(int).to_numpy()
        p = _entrenar("M2", dev, val, num, cat, y_dev=yd)
        boot = np.array([_metricas(yv, p, wv * k) for k in indices_boot(yv, 500)])
        base = _metricas(yv, p, wv)
        fila = {"cortes": nom, "modelo": "M2", "particion": "validacion"}
        for j, n in enumerate(NOM):
            lo, hi = ic(boot[:, j])
            fila.update({n: base[j], f"{n}_ic_inf": lo, f"{n}_ic_sup": hi})
        fila["auc_binaria_modsev"] = Binaria(yv >= 2, p[:, 2] + p[:, 3]).auc(wv)
        fila["auprc_binaria_modsev"] = Binaria(yv >= 2, p[:, 2] + p[:, 3]).ap(wv)
        fila["prevalencia_modsev_validacion"] = float(np.average(yv >= 2, weights=wv))
        modelos.append(fila)
        print("  cortes", nom, round(fila["f1_macro"], 4), round(fila["auc_macro_ovr"], 4), flush=True)
    tabla("a07b_umbrales_fies_modelo_M2_val", modelos)
    guardar("a07b_umbrales_fies", {"nota": "cortes alternativos elegidos post hoc como contraste; no son una calibración",
                                   "distribucion": filas, "corte_binario": binarios, "M2_en_validacion": modelos})


# ------------------------------------------------------------------ 7c. umbral de decisión (Validación)
def a7c_decision():
    filas = []
    dev, val = _dev_val()
    g = val["hogar_uid"].to_numpy()
    estr = etiqueta_estrato(val)
    for m in ["M1", "M2", "M3", "M4", "M5"]:
        z = pred("val", m)
        assert np.array_equal(z["uid"], val["hogar_uid"].to_numpy().astype(str))
        y, w = z["y"], z["w"]
        cal = resultado(m)["final"]["calibrador"]
        p_raw, p_cal = z["proba"], aplicar_calibrador(cal, z["proba"])
        mult = optimizar_multiplicadores(y, p_cal, w)["multiplicadores"]
        mult_raw = optimizar_multiplicadores(y, p_raw, w)["multiplicadores"]
        umb = umbral_clase_severa(y, p_raw, w)
        # estimación cruzada dentro de Validación (ajuste en 4/5, medida en 1/5) para reducir el optimismo
        cf_m, cf_u = np.zeros(len(y), int), np.zeros(len(y), int)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(p_raw, estr, g):
            mm = optimizar_multiplicadores(y[tr], p_raw[tr], w[tr])["multiplicadores"]
            cf_m[te] = aplicar_multiplicadores(p_raw[te], mm)
            cf_u[te] = predecir_con_umbral(p_raw[te], umbral_clase_severa(y[tr], p_raw[tr], w[tr]))
        reglas = [("argmax (sin calibrar)", p_raw.argmax(1), None), ("argmax (isotónica)", p_cal.argmax(1), None),
                  ("multiplicadores sobre calibradas", aplicar_multiplicadores(p_cal, mult), mult),
                  ("multiplicadores sobre sin calibrar", aplicar_multiplicadores(p_raw, mult_raw), mult_raw),
                  ("umbral severa (esp>=0,70)", predecir_con_umbral(p_raw, umb), [umb]),
                  ("multiplicadores, ajuste cruzado", cf_m, None), ("umbral severa, ajuste cruzado", cf_u, None)]
        base_hat = p_raw.argmax(1)
        boots = list(indices_boot(y, 500))
        for nom, hat, par in reglas:
            def med(ww, h):
                cm = confusion(y, h, ww)
                r = desde_confusion(cm)
                esp = ww[(y != 3) & (h != 3)].sum() / ww[y != 3].sum()
                return np.array([r["f1_macro"], r["exactitud_balanceada"], r["sensibilidad"][3], esp, r["precision"][3]])
            base = med(w, hat)
            d = np.array([med(w * c, hat)[0] - med(w * c, base_hat)[0] for c in boots])
            lo, hi = ic(d)
            filas.append({"modelo": m, "regla": nom, "parametros": None if par is None else " ".join(f"{x:.3f}" for x in par),
                          "f1_macro": base[0], "exactitud_balanceada": base[1], "sensibilidad_severa": base[2],
                          "especificidad_severa": base[3], "vpp_severa": base[4],
                          "delta_f1_vs_argmax": base[0] - med(w, base_hat)[0], "delta_f1_ic_inf": lo, "delta_f1_ic_sup": hi})
    tabla("a07c_umbral_decision_validacion", filas)
    guardar("a07c_umbral_decision", {"nota": "ajustado y medido en Validación (optimista, salvo filas de ajuste cruzado); "
                                             "la isotónica también se ajustó en Validación", "filas": filas})


# ------------------------------------------------------------------ 7d. variables e imputación
def a7d_variables_imputacion():
    dev, val = _dev_val()
    y, w = val["fies_nivel"].to_numpy().astype(int), val["factor_expansion"].to_numpy(float)
    abl, imp, repro = [], [], {}
    for m in ["M2", "M3"]:
        r = resultado(m)
        num, cat = r["features_num"], r["features_cat"]
        t0 = time.time()
        base = _entrenar(m, dev, val, num, cat)
        guardada = pred("val", m)["proba"]
        repro[m] = {"max_dif_probabilidad_vs_guardada": float(np.abs(base - guardada).max()),
                    "f1_reentrenado": _metricas(y, base, w)[0], "f1_guardado": _metricas(y, guardada, w)[0],
                    "segundos": round(time.time() - t0, 1)}
        print("  reproducción", m, repro[m], flush=True)
        boots = list(indices_boot(y, 500))
        fb = _metricas(y, base, w)
        abl.append({"modelo": m, "variante": "completo", "n_variables": len(num) + len(cat), **{n: fb[j] for j, n in enumerate(NOM)}})
        variantes = []
        for d, vs in DOMINIOS.items():
            variantes.append((f"sin {d}", [v for v in num if v not in vs], [v for v in cat if v not in vs]))
        for d, vs in DOMINIOS.items():
            variantes.append((f"solo {d}", [v for v in num if v in vs], [v for v in cat if v in vs]))
        variantes.append(("sin departamento", num, [v for v in cat if v != "departamento"]))
        variantes.append(("sin sexo del jefe", num, [v for v in cat if v != "sexo_jefe"]))
        for nom, n2, c2 in variantes:
            p = _entrenar(m, dev, val, n2, c2)
            abl.append({"modelo": m, "variante": nom, "n_variables": len(n2) + len(c2), **_comparar(y, w, base, p, boots)})
            print("  ", m, nom, round(abl[-1]["f1_macro"], 4), round(abl[-1]["delta_auc_macro_ovr"], 4), flush=True)
        tabla("a07d_ablacion_validacion", abl)
        alternativas = {
            "media (numéricas)": {"pre__num__imputador": SimpleImputer(strategy="mean")},
            "constante -1 + indicador": {"pre__num__imputador": SimpleImputer(strategy="constant", fill_value=-1, add_indicator=True),
                                         "pre__cat__imputador": SimpleImputer(strategy="constant", fill_value="faltante")},
            "mediana + indicador": {"pre__num__imputador": SimpleImputer(strategy="median", add_indicator=True)},
            "iterativa (numéricas)": {"pre__num__imputador": IterativeImputer(max_iter=10, random_state=42)},
        }
        for nom, cambio in alternativas.items():
            p = _entrenar(m, dev, val, num, cat, ajustar_pre=cambio)
            imp.append({"modelo": m, "imputacion": nom, **_comparar(y, w, base, p, boots)})
            print("  ", m, nom, round(imp[-1]["delta_f1_macro"], 4), flush=True)
        n3 = [v for v in num if v != "asistencia_escolar"]
        p = _entrenar(m, dev, val, n3, cat)
        imp.append({"modelo": m, "imputacion": "excluir asistencia_escolar (61 % faltante)", **_comparar(y, w, base, p, boots)})
        tabla("a07d_imputacion_validacion", imp)
    faltantes = {v: float(dev[v].isna().mean()) for v in resultado("M2")["features_num"] + resultado("M2")["features_cat"]
                 if dev[v].isna().any()}
    guardar("a07d_variables_imputacion", {"evaluacion": "entrenado en Desarrollo, medido en Validación; IC bootstrap pareado "
                                                        "500 réplicas; sin Optuna (hiperparámetros del modelo completo)",
                                          "reproduccion_base": repro, "proporcion_faltante_desarrollo": faltantes,
                                          "ablacion": abl, "imputacion": imp})
    fig_ablacion(pd.DataFrame(abl))


def fig_ablacion(t):
    from matplotlib.ticker import MaxNLocator
    plt = estilo()
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    orden = [v for v in t[t.modelo == "M2"]["variante"] if v != "completo"]
    pos = np.arange(len(orden))
    for ax, (col, tit) in zip(ejes, [("f1_macro", "Cambio en F1 macro"), ("auc_macro_ovr", "Cambio en AUC-ROC macro")]):
        for m, color, dy in (("M2", NARANJA, -0.16), ("M3", AZUL, 0.16)):
            s = t[t.modelo == m].set_index("variante").loc[orden]
            v = s[f"delta_{col}"].to_numpy(float)
            err = np.maximum(0, [v - s[f"delta_{col}_ic_inf"].to_numpy(float), s[f"delta_{col}_ic_sup"].to_numpy(float) - v])
            ax.errorbar(v, pos + dy, xerr=err, fmt="o", ms=3, lw=0.8, color=color, label=m)
        ax.axvline(0, color="black", lw=0.7, ls=":")
        ax.set_title(tit)
        ax.set_yticks(pos, orden)
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 4, 5, 10]))
        coma(ax, "x", 2)
    ejes[0].invert_yaxis()
    ejes[0].legend(loc="lower left")
    fig.tight_layout()
    guardar_figura(fig, "fig_r06_ablacion_dominios")


def a7():
    a7a_esquemas()
    a7b_umbrales_fies()
    a7c_decision()
    a7d_variables_imputacion()


# ------------------------------------------------------------------ 8. V1c
def a8_v1c(semillas=(42, 43, 44)):
    df, part, _ = particion()
    dev = df.iloc[part["desarrollo"]].reset_index(drop=True)
    y, w = dev["fies_nivel"].to_numpy().astype(int), dev["factor_expansion"].to_numpy(float)
    estr = etiqueta_estrato(dev)
    # el conglomerado de la ENAHO identifica la unidad primaria de muestreo
    grupos = {"hogar_uid": dev["hogar_uid"].to_numpy(), "conglomerado": dev["conglome"].astype(str).to_numpy()}
    filas, oof = [], {}
    for m in ["M1", "M2", "M3"]:
        r = resultado(m)
        num, cat = r["features_num"], r["features_cat"]
        X = preparar_matriz(dev, num, cat)
        for s in semillas:
            for esq, g in grupos.items():
                proba = np.zeros((len(dev), 4))
                for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, estr, g)):
                    assert not (set(g[tr]) & set(g[te]))
                    t0 = time.time()
                    pipe = construir_pipeline(m, r["final"]["hiperparametros"], num, cat)
                    ajustar_pipeline(pipe, X.iloc[tr], y[tr], None, dev["hogar_uid"].to_numpy()[tr])
                    proba[te] = predecir_proba(pipe, X.iloc[te])
                    del pipe
                    gc.collect()
                    met = _metricas(y[te], proba[te], w[te])
                    comp = float(np.isin(dev["conglome"].to_numpy()[te], dev["conglome"].to_numpy()[tr]).mean())
                    filas.append({"modelo": m, "agrupacion": esq, "semilla": s, "pliegue": k, "n_val": len(te),
                                  "hogares_con_conglomerado_visto": comp, **{n: met[j] for j, n in enumerate(NOM)},
                                  "segundos": round(time.time() - t0, 1)})
                oof[(m, s, esq)] = proba
                print("  ", m, s, esq, round(np.mean([f["f1_macro"] for f in filas[-5:]]), 4), flush=True)
                tabla("a08_v1c_pliegues", filas)
    t = pd.DataFrame(filas)
    # bootstrap pareado por CONGLOMERADO sobre las predicciones fuera de muestra (mismos hogares en ambos esquemas)
    cong = pd.factorize(dev["conglome"])[0]
    nc = cong.max() + 1
    rng = np.random.default_rng(42)
    resumen = []
    for m in ["M1", "M2", "M3"]:
        boots = [np.bincount(rng.integers(0, nc, nc), minlength=nc)[cong].astype(float) for _ in range(N_BOOT // 2)]
        for j, met in enumerate(NOM[:3]):
            fila = {"modelo": m, "metrica": met}
            for esq in grupos:
                v = t[(t.modelo == m) & (t.agrupacion == esq) & (t.semilla == 42)][met].to_numpy()
                r_ = ic_t(v)
                fila.update({f"{esq}_media": r_["media"], f"{esq}_sd": r_["sd"], f"{esq}_ic_t_inf": r_["ic_inf"],
                             f"{esq}_ic_t_sup": r_["ic_sup"]})
                fila[f"{esq}_media_3_semillas"] = float(t[(t.modelo == m) & (t.agrupacion == esq)][met].mean())
            dif = (t[(t.modelo == m) & (t.agrupacion == "conglomerado") & (t.semilla == 42)][met].to_numpy()
                   - t[(t.modelo == m) & (t.agrupacion == "hogar_uid") & (t.semilla == 42)][met].to_numpy())
            d = ic_t(dif)
            fila.update({"dif_pliegues_media": d["media"], "dif_pliegues_ic_t_inf": d["ic_inf"], "dif_pliegues_ic_t_sup": d["ic_sup"]})
            puntos = [_metricas(y, oof[(m, s, "conglomerado")], w)[j] - _metricas(y, oof[(m, s, "hogar_uid")], w)[j] for s in semillas]
            reps = [np.mean([_metricas(y, oof[(m, s, "conglomerado")], w * b)[j] - _metricas(y, oof[(m, s, "hogar_uid")], w * b)[j]
                             for s in semillas]) for b in boots]
            lo, hi = ic(reps)
            fila.update({"dif_oof_conglomerado_menos_hogar": float(np.mean(puntos)), "dif_oof_ic_inf": lo, "dif_oof_ic_sup": hi,
                         "dif_oof_por_semilla": " ".join(f"{x:+.4f}" for x in puntos)})
            resumen.append(fila)
    tabla("a08_v1c_resumen", resumen)

    # descriptivo en Prueba (predicciones guardadas): hogares cuyo conglomerado estaba / no estaba en Desarrollo
    te = df.iloc[part["prueba"]].reset_index(drop=True)
    visto = te["conglome"].isin(set(dev["conglome"])).to_numpy()
    yt, wt = te["fies_nivel"].to_numpy().astype(int), te["factor_expansion"].to_numpy(float)
    desc = []
    for m in ["M1", "M2", "M3", "M4", "M5"]:
        p = pred("prueba", m)["proba"]
        for nom, s in (("conglomerado visto en Desarrollo", visto), ("conglomerado no visto", ~visto)):
            boot = np.array([_metricas(yt[s], p[s], wt[s] * c) for c in indices_boot(yt[s], 500)])
            base = _metricas(yt[s], p[s], wt[s])
            fila = {"modelo": m, "subconjunto": nom, "n": int(s.sum())}
            for j, n in enumerate(NOM[:3]):
                lo, hi = ic(boot[:, j])
                fila.update({n: base[j], f"{n}_ic_inf": lo, f"{n}_ic_sup": hi})
            desc.append(fila)
    tabla("a08_prueba_conglomerado_visto", desc)
    guardar("a08_v1c", {"metodo": f"CV 5 pliegues sobre Desarrollo, StratifiedGroupKFold (estrato clase x área), semillas {list(semillas)}; "
                                  "hiperparámetros del modelo final (ajustados con agrupación por hogar); sin Optuna; sin Prueba",
                        "resumen": resumen, "pliegues": filas, "prueba_visto_vs_no_visto": desc,
                        "advertencia": "IC t de 5 pliegues optimistas; los pliegues de ambos esquemas no son los mismos hogares: "
                                       "la comparación pareada válida es la de predicciones fuera de muestra"})
    plt = estilo()
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, m in enumerate(["M1", "M2", "M3"]):
        for esq, color, dx, lab in (("hogar_uid", GRIS, -0.13, "agrupado por hogar"), ("conglomerado", NARANJA, 0.13, "agrupado por conglomerado")):
            s = t[(t.modelo == m) & (t.agrupacion == esq)]["f1_macro"]
            ax.scatter(np.full(len(s), i + dx), s, s=8, color=color, alpha=0.6, label=lab if i == 0 else None)
            ax.hlines(s.mean(), i + dx - 0.1, i + dx + 0.1, color=color, lw=1.6)
    ax.set_xticks(range(3), [NOMBRE_M[m] for m in ["M1", "M2", "M3"]])
    ax.set_ylabel("F1 macro ponderado por pliegue")
    coma(ax, "y", 3)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.15), ncol=2)
    guardar_figura(fig, "fig_r07_v1c")


TODOS = {"7": a7, "8": a8_v1c}
