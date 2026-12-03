"""Análisis 0-6, 11 y 12: descriptivos sobre las predicciones de Prueba YA guardadas (no se vuelve a invocar modelos)."""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

from comun import (ANALISIS, AZUL, CLASES, COLORES_M, CORRIDA, GRIS, MODELOS, N_BOOT, NARANJA, NOMBRE_C, NOMBRE_M, Binaria,
                   coma, confusion, desde_confusion, ece_binario, estilo, guardar, guardar_figura, ic, ic_sesgo, indices_boot, p_boot,
                   pf, pred, prueba_alineada, resultado, tabla)
from fsai.metrics_weighted import calcular_metricas, predecir_con_umbral
from fsai.nested_cv import aplicar_calibrador


def _calibradores():
    return {m: resultado(m)["final"]["calibrador"] for m in MODELOS}


# ------------------------------------------------------------------ 0. reproducción
def a0_reproduccion():
    te, P, y, w = prueba_alineada()
    filas, peor = [], 0.0
    for m in MODELOS:
        met = calcular_metricas(y, P[m], w)
        pub = pd.read_csv(ANALISIS / f"metricas_prueba_socio_{m}.csv")
        pub = pub[pub["ponderada"]].set_index("metrica")["valor"]
        for k, v in met.items():
            peor = max(peor, abs(v - pub[k]))
        # comprobación de las funciones rápidas usadas en el bootstrap
        r = desde_confusion(confusion(y, P[m].argmax(1), w))
        auc = np.mean([Binaria(y == c, P[m][:, c]).auc(w) for c in CLASES])
        ap = np.mean([Binaria(y == c, P[m][:, c]).ap(w) for c in CLASES])
        for a, b in ((r["f1_macro"], met["f1_macro"]), (auc, met["roc_auc_ovr"]), (ap, met["pr_auc_macro"]),
                     (r["mcc"], met["mcc"]), (r["exactitud_balanceada"], met["balanced_accuracy"])):
            assert abs(a - b) < 1e-9, (m, a, b)
        filas.append({"modelo": m, "f1_macro": met["f1_macro"], "f1_publicado": pub["f1_macro"],
                      "auc_ovr": met["roc_auc_ovr"], "auc_publicado": pub["roc_auc_ovr"],
                      "brier": met["brier"], "brier_publicado": pub["brier"]})
    tabla("a00_reproduccion", filas)
    assert peor < 1e-6, f"NO se reproducen las cifras publicadas (dif máx {peor})"
    guardar("a00_reproduccion", {"diferencia_maxima_11_metricas_x_5_modelos": peor, "filas": filas, "n_prueba": len(y)})
    print("reproducción OK; dif máx", peor)


# ------------------------------------------------------------------ 1, 2. por clase y globales
def a1_por_clase_y_globales():
    te, P, y, w = prueba_alineada()
    cal = _calibradores()
    Pc = {m: aplicar_calibrador(cal[m], P[m]) for m in MODELOS}
    filas = []
    bins = {m: {c: (Binaria(y == c, P[m][:, c]), (y == c).astype(float)) for c in CLASES} for m in MODELOS}
    hats = {m: P[m].argmax(1) for m in MODELOS}

    def medir(m, ww):
        r = desde_confusion(confusion(y, hats[m], ww))
        out = []
        for c in CLASES:
            b, yc = bins[m][c]
            out.append([r["precision"][c], r["sensibilidad"][c], r["f1"][c], b.auc(ww), b.ap(ww),
                        float(np.average((P[m][:, c] - yc) ** 2, weights=ww)), ece_binario(P[m][:, c], yc, ww),
                        float(np.average((Pc[m][:, c] - yc) ** 2, weights=ww)), ece_binario(Pc[m][:, c], yc, ww)])
        return np.array(out)

    nombres = ["precision", "sensibilidad", "f1", "auc_ovr", "auprc", "brier", "ece", "brier_calibrado", "ece_calibrado"]
    reps = {m: [] for m in MODELOS}
    for cnt in indices_boot(y):
        for m in MODELOS:
            reps[m].append(medir(m, w * cnt))
    for m in MODELOS:
        base, R = medir(m, w), np.array(reps[m])
        for c in CLASES:
            fila = {"modelo": m, "clase": c, "clase_nombre": NOMBRE_C[c], "n": int((y == c).sum()),
                    "prevalencia_ponderada": float(np.average(y == c, weights=w))}
            for j, nom in enumerate(nombres):
                lo, hi = ic_sesgo(R[:, c, j], base[c, j]) if nom.startswith("ece") else ic(R[:, c, j])
                fila.update({nom: base[c, j], f"{nom}_ic_inf": lo, f"{nom}_ic_sup": hi})
            filas.append(fila)
    t = tabla("a01_por_clase", filas)
    guardar("a01_por_clase", {"metodo": f"ponderado; bootstrap estratificado por clase, {N_BOOT} réplicas, semilla 42; "
                                        "Brier y ECE binarios uno-contra-resto (15 bins); IC del ECE: percentil desplazado por el sesgo bootstrap (el ECE bootstrap está sesgado al alza)",
                              "filas": filas})

    # 2. globales: se reutilizan los IC publicados (1000 réplicas) y se añaden las versiones calibradas
    glob = []
    for m in MODELOS:
        pub = pd.read_csv(ANALISIS / f"metricas_prueba_socio_{m}.csv")
        for _, r in pub.iterrows():
            glob.append({"modelo": m, "metrica": r["metrica"], "ponderada": bool(r["ponderada"]), "calibrada": False,
                         "valor": r["valor"], "ic_inf": r["ic_inf"], "ic_sup": r["ic_sup"], "n_boot": int(r["n_boot"]),
                         "fuente": "publicado (analisis/metricas_prueba)"})
    from fsai.evaluacion import metricas_con_ic
    for m in MODELOS:
        t2 = metricas_con_ic(y, Pc[m], w, n_boot=500)
        for _, r in t2[t2["ponderada"]].iterrows():
            glob.append({"modelo": m, "metrica": r["metrica"], "ponderada": True, "calibrada": True, "valor": r["valor"],
                         "ic_inf": r["ic_inf"], "ic_sup": r["ic_sup"], "n_boot": int(r["n_boot"]),
                         "fuente": "post hoc: calibrador isotónico de Validación aplicado a las predicciones guardadas"})
    tabla("a02_metricas_globales_ic", glob)
    guardar("a02_metricas_globales", {"filas": glob})
    _fig_por_clase(t)


def _fig_por_clase(t):
    plt = estilo()
    fig, ejes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True)
    for ax, (col, tit) in zip(ejes, [("f1", "F1"), ("auc_ovr", "AUC-ROC (uno contra resto)"), ("auprc", "AUPRC")]):
        for i, m in enumerate(MODELOS):
            s = t[t["modelo"] == m]
            x = s["clase"] + (i - 2) * 0.14
            ax.errorbar(x, s[col], yerr=[s[col] - s[f"{col}_ic_inf"], s[f"{col}_ic_sup"] - s[col]], fmt="o", ms=3,
                        lw=0.8, color=COLORES_M[m], label=m)
        if col == "auprc":
            prev = t[t["modelo"] == "M1"]["prevalencia_ponderada"]
            for c, p in enumerate(prev):
                ax.hlines(p, c - 0.4, c + 0.4, color="black", ls=":", lw=0.8)
        ax.set_title(tit)
        ax.set_xticks(CLASES, [NOMBRE_C[c] for c in CLASES], rotation=30)
        coma(ax, "y")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(*ejes[0].get_legend_handles_labels(), ncol=5, loc="upper center")
    guardar_figura(fig, "fig_r01_por_clase")


# ------------------------------------------------------------------ 3. calibración
def _curva(p, yc, w, n_bins=10):
    cortes = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(cortes, p, side="right") - 1, 0, max(len(cortes) - 2, 0))
    filas = []
    for i in np.unique(b):
        s = b == i
        filas.append((float(np.average(p[s], weights=w[s])), float(np.average(yc[s], weights=w[s])), int(s.sum())))
    return filas


def _subgrupos(te):
    return {"Total": pd.Series(["total"] * len(te)),
            "Sexo del jefe": te["sexo_jefe"].map({"H": "Hombre", "M": "Mujer"}),
            "Área": te["area"].map({"U": "Urbana", "R": "Rural"}),
            "Pobreza monetaria": te["pobreza_monetaria"].astype(int).map({0: "No pobre", 1: "Pobre"})}


def a3_calibracion():
    te, P, y, w = prueba_alineada()
    cal = _calibradores()
    curvas = []
    plt = estilo()
    fig, ejes = plt.subplots(5, 4, figsize=(7.2, 8.6), sharex=False, sharey=False)
    for i, m in enumerate(MODELOS):
        Pc = aplicar_calibrador(cal[m], P[m])
        for c in CLASES:
            ax = ejes[i, c]
            yc = (y == c).astype(float)
            tope = 0.0
            for etapa, pp, color, mk in (("sin calibrar", P[m][:, c], GRIS, "o"), ("isotónica", Pc[:, c], NARANJA, "s")):
                cur = _curva(pp, yc, w)
                curvas += [{"modelo": m, "clase": c, "etapa": etapa, "p_predicha": a, "frecuencia": b, "n": n} for a, b, n in cur]
                ax.plot([a for a, _, _ in cur], [b for _, b, _ in cur], marker=mk, ms=2.5, lw=0.9, color=color, label=etapa)
                tope = max(tope, max(a for a, _, _ in cur), max(b for _, b, _ in cur))
            tope = min(1.0, tope * 1.08)
            ax.plot([0, tope], [0, tope], color="black", lw=0.6, ls=":")
            ax.set_xlim(0, tope)
            ax.set_ylim(0, tope)
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            coma(ax, "xy", 2)
            if i == 0:
                ax.set_title(NOMBRE_C[c])
            if c == 0:
                ax.set_ylabel(f"{m}: frecuencia observada")
            if i == 4:
                ax.set_xlabel("Probabilidad predicha")
    ejes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    guardar_figura(fig, "fig_r02_calibracion_por_clase")
    tabla("a03_curvas_confiabilidad", curvas)

    grupos = _subgrupos(te)
    filas = []
    for m in MODELOS:
        Pc = aplicar_calibrador(cal[m], P[m])
        for gnom, serie in grupos.items():
            g = serie.to_numpy().astype(str)
            for val in sorted(set(g)):
                s = np.flatnonzero(g == val)
                ys, ws = y[s], w[s]
                datos_ = {}
                for etapa, pp in (("sin_calibrar", P[m][s]), ("isotonica", Pc[s])):
                    datos_[etapa] = (pp.max(1), (pp.argmax(1) == ys).astype(float),
                                     [(pp[:, c], (ys == c).astype(float)) for c in CLASES], pp)
                reps = {k: [] for k in datos_}
                for cnt in indices_boot(ys):
                    for k, (conf, ac, _, _) in datos_.items():
                        reps[k].append(ece_binario(conf, ac, ws * cnt))
                fila = {"modelo": m, "variable": gnom, "grupo": val, "n": len(s), "n_pequeno": len(s) < 50}
                for k, (conf, ac, porclase, pp) in datos_.items():
                    punto = ece_binario(conf, ac, ws)
                    lo, hi = ic_sesgo(reps[k], punto)
                    plo, phi = ic(reps[k])
                    fila.update({f"ece_{k}": punto, f"ece_{k}_ic_inf": lo, f"ece_{k}_ic_sup": hi,
                                 f"ece_{k}_ic_percentil_inf": plo, f"ece_{k}_ic_percentil_sup": phi,
                                 f"brier_{k}": float(np.average(((pp - np.eye(4)[ys]) ** 2).sum(1), weights=ws)),
                                 f"ece_severa_{k}": ece_binario(porclase[3][0], porclase[3][1], ws),
                                 f"sesgo_severa_{k}": float(np.average(porclase[3][0] - porclase[3][1], weights=ws)),
                                 f"sesgo_modsev_{k}": float(np.average(pp[:, 2] + pp[:, 3] - (ys >= 2), weights=ws))})
                filas.append(fila)
    t = tabla("a03_ece_subgrupos", filas)
    guardar("a03_calibracion", {"metodo": "calibrador isotónico ajustado en Validación y aplicado a Prueba; ECE de la etiqueta "
                                          "más probable (15 bins), IC percentil corregido por sesgo (columnas *_percentil_*: sin corregir); sesgo = probabilidad media predicha - frecuencia observada",
                                "ece_subgrupos": filas})
    fig, ejes = plt.subplots(1, 5, figsize=(7.2, 2.9), sharey=True)
    orden = t[t["modelo"] == "M2"][["variable", "grupo"]].values.tolist()
    etiquetas = [("Total" if g == "total" else g) for _, g in orden]
    for ax, m in zip(ejes, MODELOS):
        s = t[t["modelo"] == m].set_index(["variable", "grupo"]).loc[[tuple(o) for o in orden]]
        pos = np.arange(len(orden))
        for k, color, dy, lab in (("sin_calibrar", GRIS, -0.16, "sin calibrar"), ("isotonica", NARANJA, 0.16, "isotónica")):
            v = s[f"ece_{k}"].to_numpy()
            err = np.maximum(0, [v - s[f"ece_{k}_ic_inf"].to_numpy(), s[f"ece_{k}_ic_sup"].to_numpy() - v])
            ax.errorbar(v, pos + dy, xerr=err, fmt="o", ms=3, lw=0.8, color=color, label=lab)
        ax.set_title(m)
        ax.set_yticks(pos, etiquetas)
        ax.set_xlim(0, 0.2)
        ax.set_xticks([0, 0.1, 0.2])
        coma(ax, "x", 1)
        ax.set_xlabel("ECE")
    ejes[0].invert_yaxis()
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(*ejes[0].get_legend_handles_labels(), ncol=2, loc="upper center")
    guardar_figura(fig, "fig_r03_ece_subgrupos")


# ------------------------------------------------------------------ 4. contrastes
def a4_contrastes():
    te, P, y, w = prueba_alineada()
    from fsai.evaluacion import pruebas_entre_modelos
    recal = pruebas_entre_modelos(CORRIDA, "socio", MODELOS)
    pub = pd.read_csv(ANALISIS / "pruebas_estadisticas_socio.csv")
    m = recal.merge(pub, on=["prueba", "comparacion"], suffixes=("", "_pub"))
    dif_max = float((m["p_ajustado"] - m["p_ajustado_pub"]).abs().max())
    assert len(m) == len(pub) and dif_max < 1e-8, (len(m), len(pub), dif_max)
    tabla("a04_pruebas_formales", recal)

    # diferencias pareadas con bootstrap en Prueba
    from fsai.statistical_tests import holm
    hats = {k: P[k].argmax(1) for k in MODELOS}
    bins = {k: [Binaria(y == c, P[k][:, c]) for c in CLASES] for k in MODELOS}

    def medir(k, ww):
        r = desde_confusion(confusion(y, hats[k], ww))
        aucs = [b.auc(ww) for b in bins[k]]
        return [r["f1_macro"], float(np.mean(aucs)), aucs[3], r["exactitud_balanceada"], r["mcc"],
                float(np.average(((P[k] - np.eye(4)[y]) ** 2).sum(1), weights=ww))]

    nombres = ["f1_macro", "auc_macro_ovr", "auc_severa", "exactitud_balanceada", "mcc", "brier"]
    R = {k: [] for k in MODELOS}
    for cnt in indices_boot(y):
        for k in MODELOS:
            R[k].append(medir(k, w * cnt))
    R = {k: np.array(v) for k, v in R.items()}
    base = {k: medir(k, w) for k in MODELOS}
    filas = []
    for a, b in combinations(MODELOS, 2):
        for j, nom in enumerate(nombres):
            d = R[a][:, j] - R[b][:, j]
            lo, hi = ic(d)
            filas.append({"comparacion": f"{a}-{b}", "metrica": nom, "diferencia": base[a][j] - base[b][j],
                          "ic_inf": lo, "ic_sup": hi, "ee_boot": float(d.std(ddof=1)), "p_boot": p_boot(d)})
    t = pd.DataFrame(filas)
    t["p_boot_holm"] = t.groupby("metrica")["p_boot"].transform(lambda s: holm(s.to_numpy()))
    tabla("a04_diferencias_pareadas_boot", t)
    # IC de las diferencias DeLong (clase severa, sin pesos)
    from fsai.statistical_tests import delong_ovr
    dl = [{"comparacion": f"{a}-{b}", **delong_ovr(y, P[a], P[b], 3)} for a, b in combinations(MODELOS, 2)]
    for fila, aj in zip(dl, holm([f["p_valor"] for f in dl])):
        fila["p_holm"] = float(aj)
    tabla("a04_delong_severa_ic", dl)
    guardar("a04_contrastes", {"reproduccion_pruebas_publicadas_dif_max_p": dif_max,
                               "formales": recal.to_dict("records"), "delong_severa": dl,
                               "diferencias_bootstrap": t.to_dict("records"),
                               "advertencias": "DeLong sin pesos; McNemar con pesos reescalados a n efectivo de Kish; "
                                               "Wilcoxon con 5 pliegues no puede dar p<0,0625; p bootstrap aproximado"})


# ------------------------------------------------------------------ 5. departamentos
def a5_departamentos():
    te, P, y, w = prueba_alineada()
    dep = te["departamento"].astype(str).to_numpy()
    filas = []
    for m in MODELOS:
        hat = P[m].argmax(1)
        for d in sorted(set(dep)):
            s = np.flatnonzero(dep == d)
            ys, ws, hs = y[s], w[s], hat[s]
            real, hb = ys >= 2, hs >= 2
            sb = Binaria(real, P[m][s, 2] + P[m][s, 3])

            def medir(ww):
                r = desde_confusion(confusion(ys, hs, ww))
                pos, neg = ww[real].sum(), ww[~real].sum()
                return [np.average(real, weights=ww), r["f1_macro"], ww[real & hb].sum() / pos if pos else np.nan,
                        ww[~real & hb].sum() / neg if neg else np.nan, sb.auc(ww),
                        np.average(P[m][s, 2] + P[m][s, 3], weights=ww)]
            base = medir(ws)
            R = np.array([medir(ws * c) for c in indices_boot(ys)])
            # prevalencia: el IC estratificado por clase la fijaría; se usa bootstrap simple de hogares
            rng = np.random.default_rng(42)
            prev_r = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(s), len(s))
                prev_r.append(np.average(real[i], weights=ws[i]))
            R[:, 0] = prev_r
            fila = {"modelo": m, "departamento": d, "n": len(s), "n_positivos_modsev": int(real.sum()),
                    "n_severa": int((ys == 3).sum()), "n_pequeno": bool(len(s) < 50 or real.sum() < 30),
                    "sensibilidad_severa": float(np.average(hs[ys == 3] == 3, weights=ws[ys == 3])) if (ys == 3).any() else np.nan}
            for j, nom in enumerate(["prevalencia_modsev", "f1_macro", "sensibilidad_modsev", "fpr_modsev", "auc_modsev",
                                     "prob_media_modsev"]):
                lo, hi = ic(R[:, j])
                fila.update({nom: base[j], f"{nom}_ic_inf": lo, f"{nom}_ic_sup": hi})
            filas.append(fila)
    t = tabla("a05_departamentos", filas)
    resumen = {}
    for m in MODELOS:
        s = t[t["modelo"] == m]
        resumen[m] = {k: [float(s[k].min()), float(s[k].max())] for k in ("prevalencia_modsev", "f1_macro", "sensibilidad_modsev")}
        resumen[m]["spearman_prevalencia_vs_sensibilidad"] = float(s["prevalencia_modsev"].corr(s["sensibilidad_modsev"], method="spearman"))
    guardar("a05_departamentos", {"metodo": "Prueba; positivo = clases 2+3 predichas por argmax; bandera n_pequeno si n<50 o "
                                            "<30 positivos; sin estratos ni conglomerados en el IC (optimista)",
                                  "rangos": resumen, "filas": filas})
    plt = estilo()
    s = t[t["modelo"] == "M2"].sort_values("prevalencia_modsev")
    fig, ejes = plt.subplots(1, 3, figsize=(7.2, 5.2), sharey=True)
    pos = np.arange(len(s))
    etq = [f"{d.replace('_', ' ').title()} (n={n}{'*' if p else ''})" for d, n, p in zip(s["departamento"], s["n"], s["n_pequeno"])]
    for ax, (col, tit) in zip(ejes, [("prevalencia_modsev", "Prevalencia observada"), ("sensibilidad_modsev", "Sensibilidad (M2)"),
                                     ("f1_macro", "F1 macro (M2)")]):
        v = s[col].to_numpy()
        err = np.maximum(0, [v - s[f"{col}_ic_inf"].to_numpy(), s[f"{col}_ic_sup"].to_numpy() - v])
        colores = [GRIS if p else AZUL for p in s["n_pequeno"]]
        ax.errorbar(v, pos, xerr=err, fmt="none", ecolor="#999999", lw=0.8)
        ax.scatter(v, pos, c=colores, s=12, zorder=3)
        ax.set_title(tit)
        coma(ax, "x", 1)
        ax.set_yticks(pos, etq)
    fig.tight_layout()
    guardar_figura(fig, "fig_r04_departamentos")


# ------------------------------------------------------------------ 6. equidad interseccional
def a6_interseccional():
    te, P, y, w = prueba_alineada()
    from fsai.fairness import brechas_por_grupo
    # reproducción de una fila publicada de equidad.csv
    pub = pd.read_csv(ANALISIS / "equidad.csv")
    pub = pub[(pub.codigo == "M2") & (pub.escenario == "socio") & (pub.objetivo == "ia_binaria") & (pub.grupo_col == "sexo_jefe")]
    hat = P["M2"].argmax(1)
    modsev = np.isin(hat, [2, 3]).astype(int)
    r = brechas_por_grupo(te, y, hat, "sexo_jefe", [2, 3], n_boot=200)
    for g, v in zip(pub["grupo"], pub["tpr"]):
        assert abs(float(r.set_index("grupo").loc[g, "tpr"]) - v) < 1e-9
    clave = (te["sexo_jefe"].map({"H": "Hombre", "M": "Mujer"}) + " | " + te["area"].map({"U": "Urbana", "R": "Rural"})
             + " | " + te["pobreza_monetaria"].astype(int).map({0: "No pobre", 1: "Pobre"})).to_numpy()
    real, hb = y >= 2, modsev.astype(bool)
    grupos = sorted(set(clave))
    ref = max(grupos, key=lambda g: (clave == g).sum())
    rng = np.random.default_rng(42)
    boot = {}
    for g in grupos:
        i = np.flatnonzero(clave == g)
        reps = []
        for _ in range(N_BOOT):
            b = rng.choice(i, len(i))
            rb, hbb, wb = real[b], hb[b], w[b]
            pos, neg = wb[rb].sum(), wb[~rb].sum()
            reps.append((wb[rb & hbb].sum() / pos if pos else np.nan, wb[~rb & hbb].sum() / neg if neg else np.nan))
        boot[g] = np.array(reps)
    filas = []
    punto = {}
    for g in grupos:
        s = clave == g
        punto[g] = (w[s & real & hb].sum() / w[s & real].sum(), w[s & ~real & hb].sum() / w[s & ~real].sum())
    for g in grupos:
        s = clave == g
        npos = int((s & real).sum())
        fila = {"grupo": g, "n": int(s.sum()), "positivos": npos, "es_referencia": g == ref,
                "n_pequeno": bool(s.sum() < 50 or npos < 30),
                "prevalencia_modsev": float(np.average(real[s], weights=w[s])),
                "tasa_alerta_predicha": float(np.average(hb[s], weights=w[s]))}
        for j, nom in enumerate(["tpr", "fpr"]):
            lo, hi = ic(boot[g][:, j])
            d = boot[g][:, j] - boot[ref][:, j] if g != ref else np.zeros(N_BOOT)
            dlo, dhi = ic(d) if g != ref else (np.nan, np.nan)
            fila.update({nom: punto[g][j], f"{nom}_ic_inf": lo, f"{nom}_ic_sup": hi,
                         f"brecha_{nom}": punto[g][j] - punto[ref][j], f"brecha_{nom}_ic_inf": dlo, f"brecha_{nom}_ic_sup": dhi})
        filas.append(fila)
    t = tabla("a06_equidad_interseccional_M2", filas)
    guardar("a06_interseccional", {"modelo": "M2", "positivo": "moderada o severa (argmax en 2/3)", "referencia": ref,
                                   "filas": filas, "nota": "no concluir en grupos con n_pequeno"})
    plt = estilo()
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    s = t.sort_values("grupo")
    pos = np.arange(len(s))
    etq = [f"{g} (n={n}; pos={p}){'*' if sm else ''}" for g, n, p, sm in zip(s.grupo, s.n, s.positivos, s.n_pequeno)]
    for ax, (col, tit) in zip(ejes, [("tpr", "Sensibilidad (TPR)"), ("fpr", "Falsos positivos (FPR)")]):
        v = s[col].to_numpy()
        err = np.maximum(0, [v - s[f"{col}_ic_inf"].to_numpy(), s[f"{col}_ic_sup"].to_numpy() - v])
        ax.errorbar(v, pos, xerr=err, fmt="o", ms=3.5, lw=0.9, color=AZUL)
        ax.axvline(float(s[s.es_referencia][col].iloc[0]), color=NARANJA, lw=0.8, ls="--")
        ax.set_title(tit)
        ax.set_yticks(pos, etq)
        ax.set_xlim(0, 1)
        coma(ax, "x", 1)
    ejes[0].invert_yaxis()
    fig.tight_layout()
    guardar_figura(fig, "fig_r05_equidad_interseccional")


# ------------------------------------------------------------------ 11. errores
def a11_errores():
    te, P, y, w = prueba_alineada()
    m = "M2"
    p = P[m]
    hat = p.argmax(1)
    cm = confusion(y, hat, w)
    n = confusion(y, hat, np.ones(len(y)))
    filas = [{"real": NOMBRE_C[i], "predicha": NOMBRE_C[j], "n": int(n[i, j]), "peso": cm[i, j],
              "pct_fila_ponderado": cm[i, j] / cm[i].sum()} for i in CLASES for j in CLASES]
    tabla("a11_confusion_M2", filas)
    dist = {"error_exacto": float(np.average(hat != y, weights=w)),
            "error_adyacente_1_nivel": float(np.average(np.abs(hat - y) == 1, weights=w)),
            "error_2_o_mas_niveles": float(np.average(np.abs(hat - y) >= 2, weights=w)),
            "subestima": float(np.average(hat < y, weights=w)), "sobreestima": float(np.average(hat > y, weights=w))}
    variables = {"Sexo del jefe": te["sexo_jefe"], "Área": te["area"], "Región natural": te["region_natural"],
                 "Pobreza monetaria": te["pobreza_monetaria"].astype(int), "Grupo de edad del jefe": te["grupo_edad_jefe"],
                 "Educación del jefe": te["grupo_educ_jefe"], "Menor de 5 años": te["tiene_menor5"].astype(int)}
    sub = []
    for nom, serie in variables.items():
        g = serie.astype(str).to_numpy()
        for val in sorted(set(g)):
            s = g == val
            if val == "nan":
                continue
            mods = s & (y >= 2)
            sev = s & (y == 3)
            sub.append({"variable": nom, "grupo": val, "n": int(s.sum()), "n_pequeno": bool(s.sum() < 50),
                        "error_ponderado": float(np.average(hat[s] != y[s], weights=w[s])),
                        "error_2mas": float(np.average(np.abs(hat[s] - y[s]) >= 2, weights=w[s])),
                        "fn_modsev": float(np.average(hat[mods] < 2, weights=w[mods])) if mods.any() else np.nan,
                        "fp_modsev": float(np.average(hat[s & (y < 2)] >= 2, weights=w[s & (y < 2)])),
                        "n_severa": int(sev.sum()),
                        "fn_severa": float(np.average(hat[sev] != 3, weights=w[sev])) if sev.any() else np.nan})
    tabla("a11_errores_subgrupo_M2", sub)
    # perfil de falsos negativos de severa
    sev = y == 3
    fn, tp = sev & (hat != 3), sev & (hat == 3)
    perfil = []

    def media(serie, s):
        v = pd.to_numeric(serie, errors="coerce").to_numpy(float)
        ok = s & np.isfinite(v)
        return float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan

    columnas = {"Ingreso per cápita": te["ingreso_pc"], "Gasto per cápita": te["gasto_pc"],
                "Gasto alimentario per cápita": te["gasto_alim_pc"], "Pobreza monetaria (prop.)": te["pobreza_monetaria"],
                "Nivel educativo del jefe (código)": te["nivel_educ_jefe"], "Edad del jefe": te["edad_jefe"],
                "Miembros": te["n_miembros"], "Hacinamiento": te["hacinamiento"], "Sin agua potable (prop.)": 1 - te["agua_potable"],
                "Sin saneamiento (prop.)": 1 - te["saneamiento"], "Rural (prop.)": (te["area"] == "R").astype(float),
                "Sierra (prop.)": (te["region_natural"] == "sierra").astype(float),
                "Jefa mujer (prop.)": (te["sexo_jefe"] == "M").astype(float)}
    for nom, serie in columnas.items():
        perfil.append({"caracteristica": nom, "severa_no_detectada": media(serie, fn), "severa_detectada": media(serie, tp),
                       "todas_severas": media(serie, sev), "toda_la_prueba": media(serie, np.ones(len(y), bool))})
    tabla("a11_perfil_fn_severa_M2", perfil)
    destino = {NOMBRE_C[c]: float(np.average(hat[fn] == c, weights=w[fn])) for c in (0, 1, 2)}
    guardar("a11_errores", {"modelo": m, "resumen": dist, "n_severa": int(sev.sum()), "n_fn_severa": int(fn.sum()),
                            "n_tp_severa": int(tp.sum()), "destino_fn_severa": destino, "confusion": filas,
                            "subgrupos": sub, "perfil_fn_severa": perfil,
                            "nota": "medias ponderadas descriptivas, sin pruebas; M2 es el de mayor F1 macro en Prueba"})
    plt = estilo()
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in CLASES:
        for j in CLASES:
            ax.text(j, i, f"{pf(100 * pct[i, j], 1)} %\n(n={int(n[i, j])})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else "black", fontsize=7)
    ax.set_xticks(CLASES, [NOMBRE_C[c] for c in CLASES])
    ax.set_yticks(CLASES, [NOMBRE_C[c] for c in CLASES])
    ax.set_xlabel("Clase predicha (M2)")
    ax.set_ylabel("Clase observada")
    guardar_figura(fig, "fig_r09_confusion_M2")


# ------------------------------------------------------------------ 12. clase severa
def a12_severa():
    te, P, y, w = prueba_alineada()
    sev = y == 3
    filas = []
    for m in MODELOS:
        umbral = resultado(m)["final"]["validacion"]["umbral_severa"]
        b = Binaria(sev, P[m][:, 3])
        reglas = {"argmax": P[m].argmax(1) == 3, "umbral_validacion": predecir_con_umbral(P[m], umbral) == 3}
        pub = json.loads((ANALISIS / f"extra_socio_{m}.json").read_text(encoding="utf-8"))["foco_severa"]

        def medir(ww, ps):
            tp, fp = ww[sev & ps].sum(), ww[~sev & ps].sum()
            fn, tn = ww[sev & ~ps].sum(), ww[~sev & ~ps].sum()
            sens = tp / (tp + fn)
            vpp = tp / (tp + fp) if tp + fp else np.nan
            return [sens, tn / (tn + fp), vpp, 2 * tp / (2 * tp + fp + fn), b.auc(ww), b.ap(ww),
                    tn / (tn + fn), (tp + fp) / ww.sum()]
        nombres = ["sensibilidad", "especificidad", "vpp", "f1", "auc", "auprc", "vpn", "proporcion_alertada"]
        R = {k: [] for k in reglas}
        for cnt in indices_boot(y):
            for k, ps in reglas.items():
                R[k].append(medir(w * cnt, ps))
        for k, ps in reglas.items():
            base = medir(w, ps)
            assert abs(base[0] - pub[f"sensibilidad_{k}"]) < 1e-9 and abs(base[1] - pub[f"especificidad_{k}"]) < 1e-9
            arr = np.array(R[k])
            fila = {"modelo": m, "regla": k, "umbral": umbral if k != "argmax" else None, "n_severa": int(sev.sum()),
                    "n_alertados": int(ps.sum()), "prevalencia_severa": float(np.average(sev, weights=w))}
            for j, nom in enumerate(nombres):
                lo, hi = ic(arr[:, j])
                fila.update({nom: base[j], f"{nom}_ic_inf": lo, f"{nom}_ic_sup": hi})
            filas.append(fila)
    tabla("a12_clase_severa", filas)
    guardar("a12_clase_severa", {"filas": filas, "nota": "umbral fijado en Validación (especificidad>=0,70); aquí solo se describe en Prueba"})


TODOS = {"0": a0_reproduccion, "1": a1_por_clase_y_globales, "3": a3_calibracion, "4": a4_contrastes,
         "5": a5_departamentos, "6": a6_interseccional, "11": a11_errores, "12": a12_severa}
