"""Reúne partes_r2/*.json en tablas/r2_*.csv, resultados_ronda2.json y figuras/r2_*.png (rótulos en español)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as t_dist  # noqa: E402

from a2_comun import leer_parte  # noqa: E402
from comun import (AQUI, AZUL, GRIS, MODELOS, MORADO, NARANJA, NOMBRE_M, TABLAS, VERDE, _limpiar, coma, estilo,  # noqa: E402
                   guardar_figura, tabla)
from fsai.config import FEATURES_SOCIO_TERR_NUM as TERR  # noqa: E402

COLOR = {"M1": AZUL, "M2": NARANJA, "M3": VERDE, "M4": MORADO, "M5": GRIS}
ETIQ_TERR = {
    "terr_desnutricion_cronica_pct": "Desnutrición crónica infantil", "terr_anemia_ninos_pct": "Anemia infantil",
    "terr_anemia_mujeres_pct": "Anemia en mujeres", "terr_hogares_programa_social_pct": "Hogares con programa social",
    "terr_hogares_juntos_pct": "Hogares con Juntos", "terr_hogares_pension65_pct": "Hogares con Pensión 65",
    "terr_hogares_vaso_leche_pct": "Hogares con Vaso de Leche", "terr_mpi_indice": "Índice de pobreza multidimensional",
    "terr_mpi_incidencia_pct": "Incidencia multidimensional", "terr_mpi_intensidad_pct": "Intensidad multidimensional",
    "terr_precip_anom_pct": "Anomalía de lluvia (%)", "terr_precip_anom_z": "Anomalía de lluvia (z)",
    "terr_oni_mes": "ONI mensual (nacional)"}
NOMBRE_DEP = {"amazonas": "Amazonas", "ancash": "Áncash", "apurimac": "Apurímac", "arequipa": "Arequipa",
              "ayacucho": "Ayacucho", "cajamarca": "Cajamarca", "callao": "Callao", "cusco": "Cusco",
              "huancavelica": "Huancavelica", "huanuco": "Huánuco", "ica": "Ica", "junin": "Junín",
              "la_libertad": "La Libertad", "lambayeque": "Lambayeque", "lima": "Lima", "loreto": "Loreto",
              "madre_de_dios": "Madre de Dios", "moquegua": "Moquegua", "pasco": "Pasco", "piura": "Piura", "puno": "Puno",
              "san_martin": "San Martín", "tacna": "Tacna", "tumbes": "Tumbes", "ucayali": "Ucayali"}
ETIQ_MODELO = {"M4": "M4 Apilamiento", "M5": "M5 Autocodificador + XGBoost"}
RES: dict = {"_nota": "Segunda ronda de análisis POST HOC. Ningún modelo se eligió ni ajustó con la Prueba."}


def s1():
    filas, tiempos = [], []
    for m in MODELOS:
        for e in ("V1", "V1c", "V2_macro", "V2_lodo", "V3", "temporal"):
            p = leer_parte(f"s1_{m}_{e}")
            if p is None:
                continue
            filas += p["filas"]
            tiempos.append({"bloque": f"S1 {m} {e}", "segundos": p["segundos"], "pico_gb": p.get("pico_gb")})
    t = pd.DataFrame(filas)
    dep = t[(t.esquema == "V2_lodo") & (t.estrato != "agregado")].copy()
    tabla("r2_s1_departamentos", dep)
    tabla("r2_s1_esquemas", t[~((t.esquema == "V2_lodo") & (t.estrato != "agregado")) & (t.esquema != "temporal")])
    tabla("r2_s1_temporal", t[t.esquema == "temporal"])
    resumen = []
    for m, g in dep.groupby("modelo"):
        for met in ("f1_macro", "auc_macro_ovr", "auc_modsev"):
            for nombre, s in (("todos", g), ("sin aviso de n pequeño", g[~g.aviso_n_pequeno.astype(bool)])):
                v = s[met].to_numpy(float)
                d = s[f"delta_{met}"].to_numpy(float)
                n = len(v)
                h = t_dist.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
                hd = t_dist.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
                resumen.append({"modelo": m, "metrica": met, "departamentos": nombre, "n_departamentos": n,
                                "media": v.mean(), "ic_inf": v.mean() - h, "ic_sup": v.mean() + h, "mediana": np.median(v),
                                "minimo": v.min(), "maximo": v.max(), "de": v.std(ddof=1),
                                "media_interna_v1": s[f"v1_{met}"].mean(), "delta_medio_externo_menos_interno": d.mean(),
                                "delta_ic_inf": d.mean() - hd, "delta_ic_sup": d.mean() + hd,
                                "n_dep_peor_externo": int((d < 0).sum()),
                                "n_dep_delta_ic_bajo_cero": int((s[f"delta_{met}_ic_sup"] < 0).sum())})
    tabla("r2_s1_departamentos_resumen", resumen)
    der = leer_parte("s1_deriva")
    tabla("r2_s1_deriva_prevalencia", der["prevalencia"])
    tabla("r2_s1_prueba_por_trimestre", der["prueba_por_trimestre"])
    RES["s1_validacion_interna_externa"] = {
        "metodo": "Desarrollo (n = 22 447), hiperparámetros del modelo final, sin Optuna; referencia V1 = CV de 5 pliegues "
                  "agrupada por hogar sobre los mismos hogares; IC bootstrap por conglomerado (500)",
        "resumen_departamentos": resumen,
        "agregados": t[t.estrato == "agregado"].to_dict("records"),
        "macrorregion": t[(t.esquema == "V2_macro") & (t.estrato != "agregado")].to_dict("records"),
        "area": t[(t.esquema == "V3") & (t.estrato != "agregado")].to_dict("records"),
        "temporal": t[t.esquema == "temporal"].to_dict("records"), "deriva": der}
    return t, dep, der, tiempos


def s2():
    abl = pd.read_csv(TABLAS / "a07d_ablacion_validacion.csv")
    imp = pd.read_csv(TABLAS / "a07d_imputacion_validacion.csv")
    repro = {}
    for m in ("M1", "M4", "M5"):
        p = leer_parte(f"s2_abl_{m}")
        if p is None:
            continue
        repro[m] = p["reproduccion_base"]
        f = pd.DataFrame(p["filas"])
        a = f[f.tipo == "ablacion"].drop(columns=["tipo", "segundos"])
        i = f[f.tipo == "imputacion"].drop(columns=["tipo", "segundos", "n_variables"]).rename(columns={"variante": "imputacion"})
        abl = pd.concat([abl[abl.modelo != m], pd.DataFrame([p["base"]]), a], ignore_index=True)
        imp = pd.concat([imp[imp.modelo != m], i], ignore_index=True)
    abl = abl.sort_values("modelo", kind="stable")
    imp = imp.sort_values("modelo", kind="stable")
    tabla("r2_s2_ablacion", abl)
    tabla("r2_s2_imputacion", imp)
    RES["s2_sensibilidad"] = {"evaluacion": "entrenado en Desarrollo, medido en Validación; IC bootstrap pareado (500)",
                              "reproduccion_M1_M4_M5": repro, "ablacion": abl.to_dict("records"),
                              "imputacion": imp.to_dict("records")}
    return abl, imp


def s3():
    partes = {m: leer_parte(f"s3_{m}") for m in MODELOS}
    partes = {m: p for m, p in partes.items() if p}
    t = pd.DataFrame([f for p in partes.values() for f in p["filas"]])
    tabla("r2_s3_indicadores_territoriales", t)
    RES["s3_indicadores"] = {"metodo": "CV 5 pliegues sobre Desarrollo, semillas 42-44, sin variables de ingeniería; "
                                       "IC bootstrap por conglomerado (500); sin corrección por multiplicidad",
                             "filas": t.to_dict("records"), "base": {m: p["base"] for m, p in partes.items()}}
    lodo = [f for m in MODELOS if (p := leer_parte(f"s3lodo_{m}")) for f in p["filas"]]
    if lodo:
        tabla("r2_s3_departamento_excluido_con_indicadores", lodo)
        RES["s3_indicadores"]["departamento_excluido_con_indicadores"] = lodo
    return t, [{"bloque": f"S3 {m}", "segundos": p["segundos"], "pico_gb": p.get("pico_gb")} for m, p in partes.items()]


def s4_s5():
    r = leer_parte("s4_rasch")
    tabla("r2_s4_rasch_items", r["items"])
    tabla("r2_s4_rasch_puntajes", r["puntajes"])
    tabla("r2_s4_rasch_escenarios", r["escenarios"])
    tabla("r2_s4_rasch_grupos", r["grupos"])
    RES["s4_rasch_equiparado"] = r
    RES["s5_pobreza"] = leer_parte("s5_pobreza")
    return r


# ------------------------------------------------------------------ figuras
def fig_departamentos(dep):
    plt = estilo()
    ms = ["M2", "M3"]
    base = dep[dep.modelo == "M2"].sort_values("auc_modsev")
    orden = list(base.estrato)
    pos = np.arange(len(orden))
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 6.0), sharey=True)
    for ax, (met, tit) in zip(ejes, [("auc_modsev", "AUC-ROC (moderada o severa)"), ("f1_macro", "F1 macro (4 clases)")]):
        for m, dy in zip(ms, (-0.17, 0.17)):
            s = dep[dep.modelo == m].set_index("estrato").loc[orden]
            v = s[met].to_numpy(float)
            err = np.maximum(0, [v - s[f"{met}_ic_inf"].to_numpy(float), s[f"{met}_ic_sup"].to_numpy(float) - v])
            ax.errorbar(v, pos + dy, xerr=err, fmt="o", ms=3, lw=0.7, color=COLOR[m], label=f"{m}, departamento excluido")
        s = dep[dep.modelo == "M2"].set_index("estrato").loc[orden]
        ax.scatter(s[f"v1_{met}"], pos - 0.17, marker="x", s=18, lw=0.8, color="black", label="M2, validación interna", zorder=3)
        ax.set_title(tit)
        coma(ax, "x", 2)
        ax.grid(axis="x", lw=0.3, alpha=0.5)
    ejes[0].axvline(0.5, color=GRIS, lw=0.7, ls=":")
    s = base.set_index("estrato").loc[orden]
    ejes[0].set_yticks(pos, [f"{NOMBRE_DEP[d]}{' *' if a else ''} (n={n})" for d, a, n in zip(orden, s.aviso_n_pequeno, s.n)])
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.55, 0.025))
    fig.text(0.01, 0.004, "* pocos casos: n < 500, menos de 100 hogares con inseguridad moderada o severa, o menos de 30 con severa", fontsize=7)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    guardar_figura(fig, "r2_fig1_departamento_excluido")


def fig_esquemas(t):
    plt = estilo()
    sel = [("V1", "Hogar (V1)"), ("V1c", "Conglomerado (V1c)"), ("V3", "Urbano/rural\nestratificado (V3)"),
           ("V2_lodo", "Departamento\nexcluido (V2)"), ("V2_macro", "Región natural\nexcluida (V2)")]
    ag = t[t.estrato == "agregado"].set_index(["modelo", "esquema"])
    fig, ejes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    for ax, (met, tit) in zip(ejes, [("f1_macro", "F1 macro"), ("auc_macro_ovr", "AUC-ROC macro")]):
        ms = [m for m in MODELOS if (m, "V1") in ag.index]
        for i, m in enumerate(ms):
            for j, (e, _) in enumerate(sel):
                if (m, e) not in ag.index:
                    continue
                f = ag.loc[(m, e)]
                x = j + (i - 2) * 0.14
                ax.errorbar(x, f[met], yerr=[[max(0, f[met] - f[f"{met}_ic_inf"])], [max(0, f[f"{met}_ic_sup"] - f[met])]],
                            fmt="o", ms=3.5, lw=0.8, color=COLOR[m], label=ETIQ_MODELO.get(m, NOMBRE_M[m]) if j == 0 else None)
        ax.set_ylabel(tit)
        coma(ax, "y", 2)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    ejes[1].set_xticks(range(len(sel)), [e for _, e in sel])
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    guardar_figura(fig, "r2_fig2_esquemas_validacion")


def fig_temporal(der):
    plt = estilo()
    prev = pd.DataFrame(der["prevalencia"])
    per = pd.DataFrame(der["prueba_por_trimestre"])
    q = prev.trimestre.to_numpy()
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = ejes[0]
    for col, lab, color, mk in (("prevalencia_modsev", "Moderada o severa (puntaje ≥ 4)", NARANJA, "o"),
                                ("prevalencia_severa", "Severa (puntaje ≥ 7)", MORADO, "s"),
                                ("pobreza_monetaria", "Pobreza monetaria (hogares)", AZUL, "^")):
        v = prev[col].to_numpy() * 100
        ax.errorbar(q, v, yerr=[v - prev[f"{col}_ic_inf"] * 100, prev[f"{col}_ic_sup"] * 100 - v], fmt=mk + "-", ms=3.5,
                    lw=0.9, color=color, label=lab)
    ax.plot(q, prev.fao_equiparada_modsev * 100, "d--", ms=3.5, lw=0.9, color=VERDE, label="Moderada o severa (FAO equiparada)")
    ax.set_ylim(0, 45)
    ax.set_ylabel("% de hogares")
    ax.set_title("Prevalencia por trimestre")
    ax.legend(loc="upper right", fontsize=6.5)
    ax = ejes[1]
    for i, m in enumerate(MODELOS):
        s = per[per.modelo == m]
        x = s.trimestre + (i - 2) * 0.07
        ax.errorbar(x, s.auc_macro_ovr, yerr=[s.auc_macro_ovr - s.auc_macro_ovr_ic_inf, s.auc_macro_ovr_ic_sup - s.auc_macro_ovr],
                    fmt="o", ms=3, lw=0.7, color=COLOR[m], label=m)
    ax.set_title("AUC-ROC macro en Prueba (modelos fijos)")
    ax.legend(loc="lower right", ncol=5, fontsize=6.5, columnspacing=0.8, handletextpad=0.2)
    ax.set_ylim(0.58, 0.75)
    coma(ax, "y", 2)
    for ax in ejes:
        ax.set_xticks(q, ["ene–mar", "abr–jun", "jul–sep", "oct–dic"])
        ax.set_xlabel("Mes de entrevista, 2025")
    fig.tight_layout()
    guardar_figura(fig, "r2_fig3_deriva_trimestral")


def fig_ablacion(abl):
    from matplotlib.ticker import MaxNLocator
    plt = estilo()
    t = abl[abl.variante != "completo"]
    orden = list(dict.fromkeys(t[t.modelo == "M2"].variante))
    ms = [m for m in MODELOS if m in set(t.modelo)]
    pos = np.arange(len(orden))
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 5.0), sharey=True)
    for ax, (met, tit) in zip(ejes, [("f1_macro", "Cambio en F1 macro"), ("auc_macro_ovr", "Cambio en AUC-ROC macro")]):
        for i, m in enumerate(ms):
            s = t[t.modelo == m].set_index("variante").loc[orden]
            v = s[f"delta_{met}"].to_numpy(float)
            err = np.maximum(0, [v - s[f"delta_{met}_ic_inf"].to_numpy(float), s[f"delta_{met}_ic_sup"].to_numpy(float) - v])
            ax.errorbar(v, pos + (i - 2) * 0.15, xerr=err, fmt="o", ms=2.5, lw=0.6, color=COLOR[m], label=m)
        ax.axvline(0, color="black", lw=0.7, ls=":")
        ax.set_title(tit)
        ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 4, 5, 10]))
        coma(ax, "x", 2)
        for k in pos[:-1]:
            ax.axhline(k + 0.5, color=GRIS, lw=0.2, alpha=0.4)
    ejes[0].set_yticks(pos, orden)
    ejes[0].invert_yaxis()
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    guardar_figura(fig, "r2_fig4_ablacion_cinco_modelos")


def fig_indicadores(t):
    plt = estilo()
    ms = [m for m in MODELOS if m in set(t.modelo)]
    pos = np.arange(len(TERR))
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=True)
    for ax, (comp, tit) in zip(ejes, [("anadir_uno", "Añadir solo este indicador"),
                                      ("quitar_uno", "Quitarlo del conjunto de 13")]):
        for i, m in enumerate(ms):
            s = t[(t.modelo == m) & (t.comparacion == comp)].set_index("indicador").loc[TERR]
            v = s["delta_auc_macro_ovr"].to_numpy(float)
            err = np.maximum(0, [v - s["delta_auc_macro_ovr_ic_inf"].to_numpy(float),
                                 s["delta_auc_macro_ovr_ic_sup"].to_numpy(float) - v])
            ax.errorbar(v, pos + (i - 1) * 0.22, xerr=err, fmt="o", ms=2.8, lw=0.7, color=COLOR[m], label=m)
        ax.axvline(0, color="black", lw=0.7, ls=":")
        ax.set_title(tit)
        ax.set_xlabel("Cambio en AUC-ROC macro")
        coma(ax, "x", 3)
        ax.tick_params(axis="x", labelrotation=45)
    lim = max(abs(v) for ax in ejes for v in ax.get_xlim())
    for ax in ejes:
        ax.set_xlim(-lim, lim)
    ejes[0].set_yticks(pos, [ETIQ_TERR[x] for x in TERR])
    ejes[0].invert_yaxis()
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    guardar_figura(fig, "r2_fig5_indicadores_territoriales")


def fig_rasch(r):
    plt = estilo()
    fig, ejes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    ax = ejes[0]
    items = pd.DataFrame(r["items"])
    es = {"WORRIED": "Preocupación", "HEALTHY": "Alimentos saludables", "FEWFOOD": "Poca variedad", "SKIPPED": "Saltó comida",
          "ATELESS": "Comió menos", "RUNOUT": "Sin alimentos", "HUNGRY": "Hambre", "WHLDAY": "Un día sin comer"}
    ax.plot([-1.7, 2.2], [-1.7, 2.2], color=GRIS, lw=0.7, ls=":")
    ax.scatter(items.severidad_global_FAO, items.severidad_pais_equiparada, s=16, color=AZUL)
    despl = {"WORRIED": (4, -7), "HEALTHY": (5, -5), "FEWFOOD": (2, 6), "ATELESS": (5, -4), "SKIPPED": (5, -8),
             "RUNOUT": (-46, 4), "HUNGRY": (5, -2), "WHLDAY": (-62, -2)}
    for _, f in items.iterrows():
        ax.annotate(es[f["item"]], (f.severidad_global_FAO, f.severidad_pais_equiparada), fontsize=6.5,
                    xytext=despl[f["item"]], textcoords="offset points")
    ax.set_xlabel("Severidad en la escala global FAO")
    ax.set_ylabel("Severidad Perú 2025 equiparada")
    ax.set_title("Ítems: Perú frente al estándar global")
    ax.set_xlim(-1.7, 2.3)
    coma(ax, "xy", 1)
    ax = ejes[1]
    g = pd.DataFrame(r["grupos"]).set_index("grupo")
    of = r["inei_oficial"]["modsev"]
    x = [100 * g.loc[k, "fao_modsev_personas"] for k in of]
    ax.plot([10, 50], [10, 50], color=GRIS, lw=0.7, ls=":")
    es_dep = np.array([k.startswith("departamento") for k in of])
    ax.scatter(np.array(list(of.values()))[es_dep], np.array(x)[es_dep], s=16, color=NARANJA, label="departamentos publicados")
    ax.scatter(np.array(list(of.values()))[~es_dep], np.array(x)[~es_dep], s=18, marker="s", color=VERDE,
               label="nacional, urbano, rural")
    ax.set_xlabel("INEI, nota de prensa (%)")
    ax.set_ylabel("Este estudio, FAO equiparada (%)")
    ax.set_title("Moderada o severa, personas")
    ax.legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    guardar_figura(fig, "r2_fig6_rasch_equiparado")


def main():
    t, dep, der, tiempos = s1()
    abl, imp = s2()
    terr, t3 = s3()
    r = s4_s5()
    RES["tiempos"] = tiempos + t3
    for m in ("M1", "M4", "M5"):
        p = leer_parte(f"s2_abl_{m}")
        if p:
            RES["tiempos"].append({"bloque": f"S2 {m}", "segundos": sum(f["segundos"] for f in p["filas"]),
                                   "pico_gb": p.get("pico_gb")})
    tabla("r2_tiempos_memoria", RES["tiempos"])
    lit = AQUI / "a2_literatura.json"
    if lit.exists():
        RES["s6_literatura"] = json.loads(lit.read_text(encoding="utf-8"))
        tabla("r2_s6_literatura", RES["s6_literatura"])
    (AQUI / "resultados_ronda2.json").write_text(json.dumps(_limpiar(RES), ensure_ascii=False, indent=1), encoding="utf-8")
    fig_departamentos(dep)
    fig_esquemas(t)
    fig_temporal(der)
    fig_ablacion(abl)
    fig_indicadores(terr)
    fig_rasch(r)
    print("consolidado:", sorted(t.modelo.unique()), "S3", sorted(terr.modelo.unique()), "ablación", sorted(abl.modelo.unique()))


if __name__ == "__main__":
    main()
