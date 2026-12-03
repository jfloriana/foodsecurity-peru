"""Análisis 9, 10, 13, 14, 15, 16 y 17."""
from __future__ import annotations

import gc
import json
import platform
import subprocess
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from comun import (ANALISIS, AZUL, CMP, CORRIDA, DICCIONARIOS, DOMINIO_DE, DOMINIOS, GRIS, MODELOS, NARANJA, NOMBRE_M, TABLAS,
                   Binaria, coma, confusion, datos, desde_confusion, estilo, guardar, guardar_figura, ic, particion, pf,
                   resultado, tabla)

DELTA_INTERES = 0.02      # mínimo efecto de interés en F1 macro, PROPUESTO POST HOC


# ------------------------------------------------------------------ 9. estabilidad y potencia
def _mde_t(sd: float, n: int = 5, alpha: float = 0.05, potencia: float = 0.80, factor: float | None = None) -> float:
    """Efecto mínimo detectable (t pareada bilateral, t no central). ``factor`` = var(media)/sd^2 (1/n o Nadeau-Bengio)."""
    factor = 1.0 / n if factor is None else factor
    gl = n - 1
    tc = stats.t.ppf(1 - alpha / 2, gl)
    lo, hi = 0.0, 50.0
    for _ in range(80):
        ncp = (lo + hi) / 2
        pot = stats.nct.sf(tc, gl, ncp) + stats.nct.cdf(-tc, gl, ncp)
        lo, hi = (ncp, hi) if pot < potencia else (lo, ncp)
    return float(lo * sd * np.sqrt(factor))


def a9_potencia():
    folds = {m: np.array([f["metricas"]["ponderada"]["f1_macro"] for f in resultado(m)["folds"]]) for m in MODELOS}
    estab = []
    for m in MODELOS:
        pub = pd.read_csv(ANALISIS / f"metricas_prueba_socio_{m}.csv")
        r = pub[pub["ponderada"] & (pub["metrica"] == "f1_macro")].iloc[0]
        v = folds[m]
        estab.append({"modelo": m, "f1_pliegues_media": v.mean(), "f1_pliegues_sd": v.std(ddof=1), "f1_pliegues_min": v.min(),
                      "f1_pliegues_max": v.max(), "cv_pct": 100 * v.std(ddof=1) / v.mean(),
                      "f1_prueba": r["valor"], "ee_boot_prueba_aprox": (r["ic_sup"] - r["ic_inf"]) / 3.92})
    tabla("a09_estabilidad", estab)

    nb = 1 / 5 + 1 / 4          # corrección de Nadeau-Bengio para 5 pliegues (n_test/n_train = 1/4)
    filas = []

    def fila_pliegues(nombre, d, fuente):
        d = np.asarray(d, float)
        sd, media = d.std(ddof=1), d.mean()
        h95 = stats.t.ppf(0.975, 4) * sd / np.sqrt(5)
        h90 = stats.t.ppf(0.95, 4) * sd / np.sqrt(5)
        h90nb = stats.t.ppf(0.95, 4) * sd * np.sqrt(nb)
        filas.append({"fuente": fuente, "comparacion": nombre, "delta_f1": media, "sd_o_ee": sd, "ic95_inf": media - h95,
                      "ic95_sup": media + h95, "mde_80": _mde_t(sd), "mde_80_nadeau_bengio": _mde_t(sd, factor=nb),
                      "equivalente_±0.02": bool(media - h90 > -DELTA_INTERES and media + h90 < DELTA_INTERES),
                      "equivalente_±0.02_NB": bool(media - h90nb > -DELTA_INTERES and media + h90nb < DELTA_INTERES)})

    for a, b in combinations(MODELOS, 2):
        fila_pliegues(f"{a}-{b}", folds[a] - folds[b], "5 pliegues externos V1")
    for m in ["M1", "M2", "M3", "M6"]:
        f = {e: np.array([x["metricas"]["ponderada"]["f1_macro"] for x in resultado(m, e, CMP)["folds"]])
             for e in ("socio", "socio_terr")}
        fila_pliegues(f"{m}: socio_terr-socio", f["socio_terr"] - f["socio"], "5 pliegues externos cmp_terr30")
    boot = pd.read_csv(TABLAS / "a04_diferencias_pareadas_boot.csv")
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    for _, r in boot[boot["metrica"] == "f1_macro"].iterrows():
        lo90, hi90 = r["diferencia"] - 1.6449 * r["ee_boot"], r["diferencia"] + 1.6449 * r["ee_boot"]
        filas.append({"fuente": "bootstrap pareado en Prueba (n=4809)", "comparacion": r["comparacion"], "delta_f1": r["diferencia"],
                      "sd_o_ee": r["ee_boot"], "ic95_inf": r["ic_inf"], "ic95_sup": r["ic_sup"], "mde_80": z * r["ee_boot"],
                      "equivalente_±0.02": bool(lo90 > -DELTA_INTERES and hi90 < DELTA_INTERES)})
    t = tabla("a09_potencia_delta_f1", filas)
    rango = {f: {"mde_min": float(s["mde_80"].min()), "mde_mediana": float(s["mde_80"].median()), "mde_max": float(s["mde_80"].max()),
                 "n_equivalentes": int(s["equivalente_±0.02"].sum()), "n": len(s)} for f, s in t.groupby("fuente")}
    guardar("a09_estabilidad_potencia", {
        "minimo_efecto_de_interes_POST_HOC": DELTA_INTERES,
        "justificacion": "propuesto post hoc: ~5 % del F1 macro observado (0,35-0,37) y comparable al semiancho del IC bootstrap "
                         "de un modelo en Prueba; no estaba preespecificado",
        "metodo": "pliegues: t pareada bilateral alfa 0,05, potencia 0,80 (t no central; NB = Nadeau-Bengio); Prueba: "
                  "(1,96+0,84)*EE bootstrap pareado; equivalencia = IC 90 % dentro de ±0,02 (TOST)",
        "resumen_por_fuente": rango, "estabilidad": estab, "filas": filas})
    for k, v in rango.items():
        print(" ", k, v)


# ------------------------------------------------------------------ 10. dominios
def _base_var(nombre: str) -> str:
    pref, resto = nombre.split("__", 1)
    if pref == "cat":
        for v in ("departamento", "region_natural", "sexo_jefe", "tipo_vivienda", "material_vivienda", "area"):
            if resto == v or resto.startswith(v + "_"):
                return v
    return resto


def a10_dominios():
    filas, detalle = [], {}
    for m in ["M2", "M3"]:
        sh = json.loads((ANALISIS / f"shap_socio_{m}.json").read_text(encoding="utf-8"))["features"]
        por_var: dict[str, float] = {}
        for k, v in sh.items():
            por_var[_base_var(k)] = por_var.get(_base_var(k), 0.0) + v
        assert set(por_var) <= set(DOMINIO_DE), set(por_var) - set(DOMINIO_DE)
        total = sum(por_var.values())
        perm = pd.read_csv(ANALISIS / f"permutacion_socio_{m}.csv").set_index("variable")["importancia"]
        for d, vs in DOMINIOS.items():
            filas.append({"modelo": m, "dominio": d, "n_variables": sum(v in por_var for v in vs),
                          "shap_pct": 100 * sum(por_var.get(v, 0) for v in vs) / total,
                          "permutacion_suma_individual_prueba_publicada": float(sum(perm.get(v, 0) for v in vs))})
        detalle[m] = {k: 100 * v / total for k, v in sorted(por_var.items(), key=lambda kv: -kv[1])}

    # permutación CONJUNTA de todas las variables de un dominio, en Validación (post hoc)
    import joblib
    from fsai.models import predecir_proba
    from fsai.preprocessing import preparar_matriz
    df, part, _ = particion()
    val = df.iloc[part["validacion"]].reset_index(drop=True)
    y, w = val["fies_nivel"].to_numpy().astype(int), val["factor_expansion"].to_numpy(float)
    for m in ["M2", "M3"]:
        r = resultado(m)
        X = preparar_matriz(val, r["features_num"], r["features_cat"])
        pipe = joblib.load(CORRIDA / r["final"]["modelo"])

        def met(Xp):
            p = predecir_proba(pipe, Xp)
            return (desde_confusion(confusion(y, p.argmax(1), w))["f1_macro"],
                    float(np.mean([Binaria(y == c, p[:, c]).auc(w) for c in range(4)])))

        base = met(X)
        rng = np.random.default_rng(42)
        for d, vs in DOMINIOS.items():
            cols = [v for v in vs if v in X.columns]
            res = []
            for _ in range(20):
                Xp = X.copy()
                Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))] if len(cols) > 0 else Xp[cols]
                Xp[cols] = Xp[cols].infer_objects()
                f, a = met(Xp)
                res.append((base[0] - f, base[1] - a))
            res = np.array(res)
            fila = next(x for x in filas if x["modelo"] == m and x["dominio"] == d)
            fila.update({"perm_conjunta_val_caida_f1": res[:, 0].mean(), "perm_conjunta_val_f1_sd": res[:, 0].std(ddof=1),
                         "perm_conjunta_val_caida_auc": res[:, 1].mean(), "perm_conjunta_val_auc_sd": res[:, 1].std(ddof=1)})
        del pipe
        gc.collect()
    t = tabla("a10_dominios", filas)
    guardar("a10_dominios", {"metodo": "SHAP: suma de media|SHAP| (publicado, 500 hogares de Prueba) agrupada por dominio, en %; "
                                       "permutación conjunta: 20 repeticiones en Validación con el modelo final guardado",
                             "dominios": DOMINIOS, "filas": filas, "shap_pct_por_variable": detalle,
                             "advertencia": "la escala SHAP difiere entre M2 (probabilidad) y M3 (log-odds): comparar solo %; "
                                            "las variables correlacionadas hacen que las importancias no sean aditivas"})
    plt = estilo()
    fig, ejes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    doms = list(DOMINIOS)
    pos = np.arange(len(doms))
    for ax, (col, tit) in zip(ejes, [("shap_pct", "Importancia SHAP (%)"), ("perm_conjunta_val_caida_f1", "Caída de F1 macro al permutar"),
                                     ("perm_conjunta_val_caida_auc", "Caída de AUC macro al permutar")]):
        for m, color, dy in (("M2", NARANJA, -0.2), ("M3", AZUL, 0.2)):
            s = t[t.modelo == m].set_index("dominio").loc[doms]
            err = s[col.replace("caida_f1", "f1_sd").replace("caida_auc", "auc_sd")] if col != "shap_pct" else None
            ax.barh(pos + dy, s[col], height=0.38, color=color, label=m, xerr=err, error_kw={"lw": 0.7})
        ax.set_title(tit)
        ax.set_yticks(pos, doms)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 4, 5, 10]))
        coma(ax, "x", 0 if col == "shap_pct" else 3)
    ejes[0].invert_yaxis()
    ejes[0].legend(loc="center right")
    fig.tight_layout()
    guardar_figura(fig, "fig_r08_dominios")


# ------------------------------------------------------------------ 13. técnicos
def _hardware() -> dict:
    cmd = ("$p=Get-CimInstance Win32_Processor; $c=Get-CimInstance Win32_ComputerSystem; "
           "\"$($p.Name.Trim())|$($p.NumberOfCores)|$($p.NumberOfLogicalProcessors)|$($c.TotalPhysicalMemory)\"")
    try:
        s = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60).stdout.strip().split("|")
        return {"cpu": s[0], "nucleos": int(s[1]), "hilos": int(s[2]), "ram_gib": round(int(s[3]) / 2 ** 30, 1)}
    except Exception as exc:            # equipo sin CIM
        return {"error": str(exc)}


def a13_tecnicos():
    import joblib
    columnas = []
    casos = [(e, CORRIDA, "M1") for e in ("socio", "fies", "hibrido")] + [(e, CMP, "M1") for e in ("socio", "socio_terr")]
    nombres_cols = {}
    for esc, base, m in casos:
        r = resultado(m, esc, base)
        pipe = joblib.load(base / r["final"]["modelo"])
        pre = pipe.named_steps["pre"]
        nombres = list(pre.get_feature_names_out())
        corrida = "V1" if base == CORRIDA else "cmp_terr30"
        det = {}
        if r["features_cat"]:
            oh = pre.named_transformers_["cat"].named_steps["onehot"]
            det = {c: len(k) for c, k in zip(r["features_cat"], oh.categories_)}
        columnas.append({"corrida": corrida, "escenario": esc, "numericas": len(r["features_num"]), "categoricas": len(r["features_cat"]),
                         "columnas_tras_preprocesar": len(nombres), "niveles_one_hot": " ".join(f"{k}={v}" for k, v in det.items())})
        nombres_cols[f"{corrida}_{esc}"] = nombres
    tabla("a13_columnas_onehot", columnas)

    r5 = resultado("M5")
    pipe = joblib.load(CORRIDA / r5["final"]["modelo"])
    clf = pipe.named_steps["clf"]
    capas = [{"bloque": n, "forma": "x".join(str(d) for d in p.shape), "parametros": int(p.numel())} for n, p in clf.ae_.named_parameters()]
    tabla("a13_autoencoder_M5", capas)
    xgb = clf.xgb_
    arboles = len(xgb.get_booster().get_dump())
    ae = {"entrada": int(clf.n_features_in_), "capas_codificador": list(clf.capas), "dim_latente": int(clf.dim_latente),
          "activacion": "ReLU", "dropout": float(clf.dropout), "optimizador": "Adam", "lr": float(clf.lr_ae),
          "batch": int(clf.batch_size), "epocas_max": int(clf.epocas_ae), "epocas_ejecutadas": len(clf.historial_ae_),
          "paciencia": int(clf.paciencia), "fraccion_val_interna": float(clf.fraccion_val_ae),
          "parametros_codificador": int(sum(p.numel() for p in clf.ae_.encoder.parameters())),
          "parametros_decodificador": int(sum(p.numel() for p in clf.ae_.decoder.parameters())),
          "parametros_total": int(sum(p.numel() for p in clf.ae_.parameters())), "modo_entrada_xgb": clf.modo_entrada,
          "columnas_entrada_xgb": int(clf.n_features_in_ + (clf.dim_latente if clf.modo_entrada == "x_z" else 0)),
          "arboles_xgb": arboles, "n_estimators": int(clf.n_estimators), "max_depth": int(clf.max_depth)}
    del pipe, clf
    gc.collect()

    tiempos = []
    for corrida, base, modelos, escs in (("V1", CORRIDA, MODELOS, ("socio",)), ("cmp_terr30", CMP, ["M1", "M2", "M3", "M6"], ("socio", "socio_terr"))):
        for e in escs:
            for m in modelos:
                r = resultado(m, e, base)
                tiempos.append({"corrida": corrida, "escenario": e, "modelo": m, "ensayos_por_busqueda": r["n_trials"],
                                "segundos_total": r["segundos_total"], "horas": r["segundos_total"] / 3600,
                                "semilla": r["semilla"], "hiperparametros_finales": json.dumps(r["final"]["hiperparametros"])})
    tabla("a13_tiempos_busqueda", tiempos)
    import sklearn
    import catboost
    import xgboost
    import torch
    guardar("a13_tecnicos", {
        "columnas": columnas, "nombres_columnas_V1_socio": nombres_cols["V1_socio"], "autoencoder_M5": ae, "capas_autoencoder": capas,
        "regla_decision": "argmax de las 4 probabilidades sin calibrar (metrics_weighted.calcular_metricas); en empate exacto numpy.argmax "
                          "devuelve el índice menor (la clase menos severa). Umbral operativo severa (predecir_con_umbral): severa si "
                          "P(severa) >= umbral de Validación; si no, argmax de las otras tres (mismo desempate). Umbral = mayor "
                          "sensibilidad en Validación con especificidad >= 0,70. Multiplicadores por clase: opción V2 no usada en V1",
        "empates_exactos_en_prueba": {m: int(sum(np.sum(row == row.max()) > 1 for row in np.load(CORRIDA / f"pred_prueba_socio_{m}.npz")["proba"])) for m in MODELOS},
        "tiempos": tiempos, "hardware_ESTE_equipo": _hardware(),
        "hardware_entrenamiento_original": "No consta CPU ni RAM del entrenamiento original; los registros solo indican que se "
                                           "repartieron 32 hilos entre procesos paralelos (M1 1, M2 3, M3 6, M4 10, M5 10), por lo que "
                                           "los tiempos incluyen contención",
        "software_ESTE_equipo": {"python": platform.python_version(), "sistema": platform.platform(), "scikit-learn": sklearn.__version__,
                                 "catboost": catboost.__version__, "xgboost": xgboost.__version__, "torch": torch.__version__},
        "semillas": {"global": 42, "particion": 42, "cv_externa": 42, "optuna_pliegue_k": "42 + k", "optuna_final": 141,
                     "bootstrap": 42, "analisis_revision": "42 (V1c: 42, 43, 44)"}})
    print("  columnas:", [(c["corrida"], c["escenario"], c["columnas_tras_preprocesar"]) for c in columnas], "AE:", ae["parametros_total"])


# ------------------------------------------------------------------ 14. Rasch
def a14_rasch():
    import rasch
    from fsai.catalogo_campos import FIES_PREGUNTAS
    sim = rasch.verificar_con_simulacion()
    df = datos()
    df = df[df["fies_nivel"].notna()].reset_index(drop=True)
    items = [f"fies_q{i}" for i in range(1, 9)]
    X = df[items].to_numpy(float)
    assert not np.isnan(X).any()
    w = df["factor_expansion"].to_numpy(float)
    ajustes = {"sin ponderar": rasch.ajustar(X), "ponderado": rasch.ajustar(X, w)}
    for nom, s in (("urbana (ponderado)", df["area"] == "U"), ("rural (ponderado)", df["area"] == "R")):
        ajustes[nom] = rasch.ajustar(X[s.to_numpy()], w[s.to_numpy()])
    filas = []
    for nom, r in ajustes.items():
        for i in range(8):
            filas.append({"muestra": nom, "item": i + 1, "pregunta": FIES_PREGUNTAS[i + 1][1],
                          "pct_si_ponderado": float(np.average(X[:, i], weights=w)), "severidad_logit": r["severidad"][i],
                          "error_estandar": r["ee"][i], "infit": r["infit"][i], "outfit": r["outfit"][i]})
    tabla("a14_rasch_items", filas)
    raw = X.sum(1).astype(int)
    r = ajustes["ponderado"]
    nivel = {0: "seguridad", 1: "leve", 2: "leve", 3: "leve", 4: "moderada", 5: "moderada", 6: "moderada", 7: "severa", 8: "severa"}
    puntajes = [{"puntaje_bruto": k, "n": int((raw == k).sum()), "pct_ponderado": float(np.average(raw == k, weights=w)),
                 "pct_acumulado_desde_k": float(np.average(raw >= k, weights=w)), "theta_logit": r["theta"].get(k),
                 "ee_theta": r["ee_theta"].get(k), "nivel_con_cortes_1_4_7": nivel[k]} for k in range(9)]
    tabla("a14_rasch_puntajes", puntajes)
    uni = ajustes["urbana (ponderado)"]["severidad"] - ajustes["rural (ponderado)"]["severidad"]
    resumen = {n: {k: v[k] for k in ("n_no_extremos", "n_total", "fiabilidad_plana", "max_corr_residuos", "min_corr_residuos", "convergio")}
               for n, v in ajustes.items()}
    guardar("a14_rasch", {
        "metodo": "Rasch dicotómico, CML (numpy/scipy), severidades centradas en 0; infit/outfit con theta ML por puntaje; EE sin diseño muestral",
        "verificacion_simulada": sim, "items": filas, "puntajes": puntajes, "resumen": resumen,
        "dif_urbano_rural_logit_por_item": uni, "max_abs_dif_urbano_rural": float(np.abs(uni).max()),
        "orden_items_por_severidad": [int(i) + 1 for i in np.argsort(r["severidad"])],
        "limitacion": "NO se hizo la equiparación (equating) con la escala global de referencia de FAO ni se estimó la prevalencia "
                      "probabilística FIES SDG 2.1.2; la comparación con los cortes de puntaje bruto es interna"})
    print("  ponderado: sev", np.round(r["severidad"], 2), "\n  infit", np.round(r["infit"], 2), "outfit", np.round(r["outfit"], 2),
          "fiab", round(r["fiabilidad_plana"], 3), "corr max", round(r["max_corr_residuos"], 3), "DIF max", round(float(np.abs(uni).max()), 3))
    plt = estilo()
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    b, ee = r["severidad"], r["ee"]
    o = np.argsort(b)
    ejes[0].errorbar(b[o], np.arange(8), xerr=1.96 * ee[o], fmt="o", ms=3.5, color=AZUL)
    ejes[0].set_yticks(np.arange(8), [f"Ítem {i + 1}: {FIES_PREGUNTAS[i + 1][1]}" for i in o], fontsize=7)
    ejes[0].set_xlabel("Severidad (logit, IC 95 %)")
    th = [r["theta"][k] for k in range(1, 8)]
    ejes[1].errorbar(range(1, 8), th, yerr=[1.96 * r["ee_theta"][k] for k in range(1, 8)], fmt="s", ms=3.5, color=NARANJA)
    for c in (3.5, 6.5):
        ejes[1].axvline(c, color=GRIS, lw=0.8, ls="--")
    ejes[1].set_xlabel("Puntaje bruto (líneas: cortes 4 y 7)")
    ejes[1].set_ylabel("Theta (logit, ±1,96 EE)")
    coma(ejes[0], "x", 0)
    coma(ejes[1], "y", 0)
    fig.tight_layout()
    guardar_figura(fig, "fig_r10_rasch")


# ------------------------------------------------------------------ 15. POBREZA
def a15_pobreza():
    import fitz
    citas = []
    mod = DICCIONARIOS / "1031-Modulo34"
    for nombre in ["Diccionario_2025.pdf"]:
        with fitz.open(mod / nombre) as doc:
            for i, pag in enumerate(doc):
                lineas = [x.strip() for x in pag.get_text().splitlines()]
                for j, l in enumerate(lineas):
                    if l == "POBREZA":
                        citas.append({"archivo": f"datos_publicos/enaho/2025/extraido/1031-Modulo34/{nombre}", "pagina": i + 1,
                                      "linea_texto_extraido": j + 1, "texto": " / ".join(lineas[j:j + 9])})
    assert citas and all("3.No Pobre" in c["texto"] and "1.Pobre Extremo" in c["texto"] for c in citas), citas
    from fsai.fuentes_publicas import leer_csv_inei
    s = leer_csv_inei(mod / "Sumaria-2025.csv", ["MIEPERHO", "POBREZA", "FACTOR07"])
    s = s.apply(lambda c: pd.to_numeric(c.astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce"))
    assert s.notna().all().all(), s.isna().sum()
    conteo = s["POBREZA"].value_counts().sort_index()
    pw = s["FACTOR07"] * s["MIEPERHO"]
    df = datos()
    cheq = {"conteo_POBREZA_sumaria": {str(int(k)): int(v) for k, v in conteo.items()},
            "hogares_pobres_parquet": int((df["pobreza_monetaria"] == 1).sum()),
            "hogares_codigos_1_2_sumaria": int(s["POBREZA"].isin([1, 2]).sum()),
            "incidencia_personas_ponderada_pct": float(100 * pw[s["POBREZA"].isin([1, 2])].sum() / pw.sum()),
            "incidencia_hogares_ponderada_pct": float(100 * s.loc[s["POBREZA"].isin([1, 2]), "FACTOR07"].sum() / s["FACTOR07"].sum()),
            "n_hogares_sumaria": int(len(s)), "n_hogares_parquet": int(len(df))}
    assert cheq["hogares_pobres_parquet"] == cheq["hogares_codigos_1_2_sumaria"], cheq
    tabla("a15_pobreza_diccionario", citas)
    guardar("a15_pobreza", {"verificado": True, "codigos": {"1": "Pobre extremo", "2": "Pobre no extremo", "3": "No pobre"},
                            "recodificacion_del_proyecto": "{1,2} -> 1; 3 -> 0 (fuentes_publicas.py)", "citas": citas, "chequeo": cheq,
                            "pendiente": "no se contrastó la incidencia con una cifra oficial publicada del INEI para 2025"})
    print(" ", cheq)


# ------------------------------------------------------------------ 16. redundancia territorial
def _r2(y: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> float:
    w = np.ones(len(y)) if w is None else w
    s = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * s[:, None], y * s, rcond=None)
    res = y - X @ beta
    return float(1 - (w * res ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum())


def a16_territorio():
    from fsai.config import FEATURES_SOCIO_TERR_NUM
    from fsai.fuentes_territoriales import unir_territorial
    df = datos()
    df = df[df["fies_nivel"].notna()].reset_index(drop=True)
    u, rep = unir_territorial(df)
    assert rep["filas_sin_unir"] == 0
    dep = pd.get_dummies(df["departamento"]).to_numpy(float)
    dep_mes = np.column_stack([dep, pd.get_dummies(df["mes"].astype(str)).to_numpy(float)])
    socio_num = ["ingreso_pc", "gasto_pc", "gasto_alim_pc", "share_alimentario", "pobreza_monetaria", "n_ocupados", "desempleo",
                 "dependencia_economica", "nivel_educ_jefe", "n_miembros", "n_menores5", "n_menores18", "edad_jefe",
                 "n_adultos_mayores", "agua_potable", "saneamiento", "hacinamiento"]
    S = df[socio_num].apply(pd.to_numeric, errors="coerce").astype(float)
    S = S.fillna(S.median())
    for c in ("ingreso_pc", "gasto_pc", "gasto_alim_pc"):
        S[c] = np.log1p(S[c].clip(lower=0))
    Z = (S - S.mean()) / S.std()
    socio_sin_dep = np.column_stack([np.ones(len(df)), Z.to_numpy(), (df["area"] == "R").to_numpy(float),
                                     pd.get_dummies(df["region_natural"]).to_numpy(float)[:, 1:]])
    w = df["factor_expansion"].to_numpy(float)
    filas = []
    for c in FEATURES_SOCIO_TERR_NUM:
        v = u[c].to_numpy(float)
        assert not np.isnan(v).any(), c
        corr = {k: float(np.corrcoef(v, Z[k])[0, 1]) for k in socio_num}
        mayor = max(corr, key=lambda k: abs(corr[k]))
        filas.append({"indicador": c, "valores_distintos": int(len(np.unique(v))),
                      "max_valores_dentro_de_un_departamento": int(u.groupby("departamento")[c].nunique().max()),
                      "r2_departamento": _r2(v, dep), "r2_departamento_mas_mes": _r2(v, dep_mes),
                      "r2_socio_sin_departamento": _r2(v, socio_sin_dep), "corr_ingreso_log": corr["ingreso_pc"],
                      "corr_gasto_log": corr["gasto_pc"], "corr_pobreza": corr["pobreza_monetaria"],
                      "corr_educ_jefe": corr["nivel_educ_jefe"], "corr_saneamiento": corr["saneamiento"],
                      "mayor_corr_variable": mayor, "mayor_corr_r": corr[mayor]})
    tabla("a16_redundancia_territorial", filas)
    dept12 = [c for c in FEATURES_SOCIO_TERR_NUM if c != "terr_oni_mes"]
    M0 = dep
    M1 = np.column_stack([dep, (u[dept12] - u[dept12].mean()) / u[dept12].std()])
    rango0, rango1 = int(np.linalg.matrix_rank(M0)), int(np.linalg.matrix_rank(M1))
    # techo de lo que cualquier variable departamental puede explicar
    techo = []
    obj = {"ia_moderada_severa": (df["fies_nivel"].astype(int) >= 2).to_numpy(float),
           "ia_severa": (df["fies_nivel"].astype(int) == 3).to_numpy(float),
           "nivel_fies_0_3": df["fies_nivel"].astype(float).to_numpy()}
    conj = pd.factorize(df["conglome"])[0]
    for nom, v in obj.items():
        medias_c = pd.Series(v).groupby(conj).transform("mean").to_numpy()
        techo.append({"variable": nom, "r2_departamento_ponderado": _r2(v, dep, w), "r2_departamento_sin_ponderar": _r2(v, dep),
                      "r2_socio_sin_departamento_ponderado": _r2(v, socio_sin_dep, w),
                      "r2_socio_con_departamento_ponderado": _r2(v, np.column_stack([socio_sin_dep, dep]), w),
                      "r2_entre_conglomerados_sin_ponderar(optimista)": float(1 - ((v - medias_c) ** 2).sum() / ((v - v.mean()) ** 2).sum())})
    for c in ("ingreso_pc", "gasto_pc", "pobreza_monetaria", "nivel_educ_jefe"):
        techo.append({"variable": c, "r2_departamento_ponderado": _r2(Z[c].to_numpy(), dep, w), "r2_departamento_sin_ponderar": _r2(Z[c].to_numpy(), dep)})
    tabla("a16_techo_departamental", techo)
    oni = u[["mes", "terr_oni_mes"]].drop_duplicates().sort_values("mes")
    guardar("a16_redundancia_territorial", {
        "indicadores": filas, "rango_matriz_departamento": rango0, "rango_departamento_mas_12_indicadores": rango1,
        "columnas_departamento_mas_12": int(M1.shape[1]), "techo": techo,
        "oni_por_mes": {str(int(m)): float(v) for m, v in oni.to_numpy(float)},
        "argumento": "12 indicadores son función exacta del departamento (R2=1; no aumentan el rango de las dummies departamentales, "
                     "ya incluidas en 'socio'). terr_oni_mes NO es departamental: es un valor nacional por mes de entrevista."})
    print("  rango", rango0, "->", rango1)
    print(pd.DataFrame(filas)[["indicador", "valores_distintos", "r2_departamento", "r2_departamento_mas_mes", "mayor_corr_variable", "mayor_corr_r"]].round(3).to_string())
    print(pd.DataFrame(techo).round(4).to_string())


# ------------------------------------------------------------------ 17. preguntas
def a17_preguntas():
    d = json.loads((TABLAS.parent / "resultados_revision.json").read_text(encoding="utf-8"))
    pc = pd.read_csv(TABLAS / "a01_por_clase.csv")
    sev = pd.read_csv(TABLAS / "a12_clase_severa.csv")
    dom = pd.read_csv(TABLAS / "a10_dominios.csv")
    abl = pd.read_csv(TABLAS / "a07d_ablacion_validacion.csv")
    inter = pd.read_csv(TABLAS / "a06_equidad_interseccional_M2.csv")
    dep = pd.read_csv(TABLAS / "a05_departamentos.csv")
    dep = dep[dep.modelo == "M2"]
    pot = pd.read_csv(TABLAS / "a09_potencia_delta_f1.csv")
    terr = pot[pot.fuente.str.contains("cmp_terr30")]
    techo = d["a16_redundancia_territorial"]["techo"][0]
    mets = {m: pd.read_csv(ANALISIS / f"metricas_prueba_socio_{m}.csv").query("ponderada").set_index("metrica")["valor"] for m in MODELOS}

    def r(metrica):
        v = [mets[m][metrica] for m in MODELOS]
        return f"{pf(min(v))}–{pf(max(v))}"

    s2 = abl[(abl.modelo == "M2")].set_index("variante")
    d2 = dom[dom.modelo == "M2"].set_index("dominio")
    d3 = dom[dom.modelo == "M3"].set_index("dominio")
    um = sev[sev.regla == "umbral_validacion"]
    filas = [
        {"pregunta": "P1. ¿Qué capacidad predictiva alcanzan los modelos con variables socioeconómicas?",
         "respuesta": "Modesta; no apta para focalización individual.",
         "evidencia": f"Prueba: F1 macro {r('f1_macro')}; AUC-ROC {r('roc_auc_ovr')}; MCC {r('mcc')}. F1 por clase severa "
                      f"{pf(pc[pc.clase == 3].f1.min())}–{pf(pc[pc.clase == 3].f1.max())}; con umbral de Validación: sensibilidad "
                      f"{pf(um.sensibilidad.min())}–{pf(um.sensibilidad.max())}, VPP {pf(um.vpp.min())}–{pf(um.vpp.max())}."},
        {"pregunta": "P2. ¿Qué variables explican sus predicciones?",
         "respuesta": "Predomina el dominio económico; le siguen territorio, vivienda y jefatura (asociaciones del modelo, no causas).",
         "evidencia": f"SHAP económico: M2 {pf(d2.loc['Económico y laboral', 'shap_pct'], 1)} %, M3 {pf(d3.loc['Económico y laboral', 'shap_pct'], 1)} %. "
                      f"Ablación M2 en Validación (cambio de AUC macro): sin económico {pf(s2.loc['sin Económico y laboral', 'delta_auc_macro_ovr'])}, "
                      f"sin territorio {pf(s2.loc['sin Territorio', 'delta_auc_macro_ovr'])}, sin vivienda {pf(s2.loc['sin Vivienda', 'delta_auc_macro_ovr'])}."},
        {"pregunta": "P3. ¿Difiere el desempeño entre grupos?",
         "respuesta": "Sí, y de forma amplia; la diferencia es mayor al cruzar atributos y entre departamentos.",
         "evidencia": f"M2 (moderada/severa): TPR {pf(inter[~inter.n_pequeno].tpr.min(), 2)}–{pf(inter[~inter.n_pequeno].tpr.max(), 2)} y FPR "
                      f"{pf(inter[~inter.n_pequeno].fpr.min(), 2)}–{pf(inter[~inter.n_pequeno].fpr.max(), 2)} entre grupos sexo×área×pobreza; "
                      f"entre departamentos sin aviso de n pequeño, sensibilidad {pf(dep[~dep.n_pequeno].sensibilidad_modsev.min(), 2)}–"
                      f"{pf(dep[~dep.n_pequeno].sensibilidad_modsev.max(), 2)}."},
        {"pregunta": "P4. ¿Mejora la predicción el contexto territorial?",
         "respuesta": "No se demostró mejora con indicadores departamentales; el estudio no permite afirmar que el territorio no importe.",
         "evidencia": f"ΔF1 socio_terr−socio en 4 modelos: {pf(terr.delta_f1.min())} a {pf(terr.delta_f1.max())}; efecto mínimo detectable "
                      f"(80 %) {pf(terr.mde_80.min())}–{pf(terr.mde_80.max())} ({pf(terr.mde_80_nadeau_bengio.min())}–"
                      f"{pf(terr.mde_80_nadeau_bengio.max())} con Nadeau-Bengio). 12 de 13 indicadores son función exacta del departamento, "
                      f"ya incluido; departamento explica {pf(100 * techo['r2_departamento_ponderado'], 1)} % de la varianza de moderada/severa."},
    ]
    tabla("a17_preguntas", filas)
    guardar("a17_preguntas", {"filas": filas, "nota": "el estudio plantea cuatro preguntas, no hipótesis; no se formulan H0 post hoc"})
    for f in filas:
        print(" ", f["evidencia"])


TODOS = {"9": a9_potencia, "10": a10_dominios, "13": a13_tecnicos, "14": a14_rasch, "15": a15_pobreza,
         "16": a16_territorio, "17": a17_preguntas}
