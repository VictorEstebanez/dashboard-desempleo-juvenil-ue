"""
EDA — yth_empl_110 (dataset modelable permisivo)
=================================================

Análisis exploratorio sobre el dataset 'yth_empl_110_modelable.parquet'
generado por la fase ETL. Genera figuras (PNG) y tablas (CSV) que
servirán como base del Capítulo 4 (Identificación de requisitos) y
del Capítulo 5 (Descripción de la herramienta) de la memoria.

Filosofía:
  - No filtra los NA antes de describir: el missingness es información.
  - Distingue donde toque entre cohortes agregadas y desagregadas.
  - Cada bloque produce sus salidas independientemente para poder
    reejecutarlo aislado durante la redacción de la memoria.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "yth_empl_110_modelable.parquet"
FIGS = ROOT / "reports" / "figures" / "eda"
REPS = ROOT / "reports" / "tables" / "eda"
FIGS.mkdir(parents=True, exist_ok=True)
REPS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("eda")

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _disagg(df: pd.DataFrame) -> pd.DataFrame:
    """Subset sólo desagregadas (sex ∈ {F,M}, age ∈ {15-19,20-24,25-29}).
    Útil para analizar dinámicas sin double-counting de cohortes."""
    return df[(df["is_aggregate_age"] == 0) & (df["is_aggregate_sex"] == 0)]


def _save_fig(fig: plt.Figure, name: str):
    out = FIGS / f"{name}.png"
    fig.savefig(out)
    plt.close(fig)
    log.info("  figura -> %s", out.name)


def _save_csv(df: pd.DataFrame, name: str):
    out = REPS / f"{name}.csv"
    df.to_csv(out, index=False)
    log.info("  tabla  -> %s", out.name)


# ---------------------------------------------------------------------------
# 1. Estadística descriptiva
# ---------------------------------------------------------------------------

def descriptive_stats(df: pd.DataFrame):
    log.info("1. Descriptivos globales y por grupo")
    desc = df["unemp_rate"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(2)
    _save_csv(desc.rename("value").rename_axis("metric").reset_index(), "01_global_describe")

    # Por subgrupos relevantes
    by_year = (df.groupby("year", observed=True)["unemp_rate"]
                 .describe(percentiles=[.25,.5,.75])
                 .round(2).reset_index())
    _save_csv(by_year, "01_describe_by_year")

    by_sex_age = (df.groupby(["sex","age"], observed=True)["unemp_rate"]
                    .agg(["count","mean","median","std","min","max"])
                    .round(2).reset_index())
    _save_csv(by_sex_age, "01_describe_by_sex_age")

    by_country = (df.groupby("country_code", observed=True)["unemp_rate"]
                    .agg(["count","mean","median","std","min","max"])
                    .round(2).reset_index()
                    .sort_values("mean", ascending=False))
    _save_csv(by_country, "01_describe_by_country")

    return desc


# ---------------------------------------------------------------------------
# 2. Distribución del target
# ---------------------------------------------------------------------------

def distribution_target(df: pd.DataFrame):
    log.info("2. Distribución del target (histograma + log + boxplot)")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    # Histograma global
    s = df["unemp_rate"].dropna()
    axes[0].hist(s, bins=60, color="#5a8a5c", edgecolor="white")
    axes[0].set_title(f"Distribución global  (n={len(s):,})")
    axes[0].set_xlabel("Tasa de desempleo juvenil (%)")
    axes[0].set_ylabel("Frecuencia")
    axes[0].axvline(s.median(), color="#c75a4a", linestyle="--", linewidth=1,
                    label=f"mediana={s.median():.1f}%")
    axes[0].axvline(s.mean(), color="#7aa6c2", linestyle="--", linewidth=1,
                    label=f"media={s.mean():.1f}%")
    axes[0].legend(frameon=False)

    # Distribución en escala log (para ver la cola)
    axes[1].hist(np.log1p(s), bins=60, color="#d49a6a", edgecolor="white")
    axes[1].set_title("Distribución de log(1+tasa)")
    axes[1].set_xlabel("log(1 + tasa)")

    # Boxplot por sexo
    data = [df[df["sex"]==s]["unemp_rate"].dropna() for s in ["F","M","T"]]
    bp = axes[2].boxplot(data, tick_labels=["Mujeres","Hombres","Total"],
                          patch_artist=True, showfliers=True,
                          flierprops=dict(markersize=2, alpha=.3))
    for patch, color in zip(bp["boxes"], ["#c75a4a","#5a8a5c","#7aa6c2"]):
        patch.set_facecolor(color)
        patch.set_alpha(.7)
    axes[2].set_title("Distribución por sexo")
    axes[2].set_ylabel("Tasa de desempleo (%)")

    fig.suptitle("Variable objetivo: tasa de desempleo juvenil (2016-2025)",
                 fontsize=12, y=1.02)
    _save_fig(fig, "02_distribution_target")


# ---------------------------------------------------------------------------
# 3. Evolución temporal
# ---------------------------------------------------------------------------

def temporal_evolution(df: pd.DataFrame):
    log.info("3. Evolución temporal (efecto COVID, recuperación)")

    # Sólo desagregadas para evitar mezclar cohortes
    d = _disagg(df)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))

    # 3.1 Media UE por sexo y año
    g = (d.groupby(["year","sex"], observed=True)["unemp_rate"]
           .mean().reset_index())
    for sex, color in zip(["F","M"], ["#c75a4a","#5a8a5c"]):
        sub = g[g["sex"]==sex]
        label = "Mujeres" if sex=="F" else "Hombres"
        axes[0].plot(sub["year"], sub["unemp_rate"], marker="o",
                     color=color, label=label, linewidth=2)
    axes[0].axvspan(2019.5, 2021.5, alpha=.15, color="grey", label="COVID-19")
    axes[0].set_title("Tasa media UE por sexo (cohortes desagregadas)")
    axes[0].set_xlabel("Año")
    axes[0].set_ylabel("Tasa (%)")
    axes[0].set_xticks(range(2016, 2026))
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=.3)

    # 3.2 Media UE por edad y año
    g = (d.groupby(["year","age"], observed=True)["unemp_rate"]
           .mean().reset_index())
    age_colors = {"Y15-19":"#c75a4a", "Y20-24":"#d49a6a", "Y25-29":"#7aa6c2"}
    for age, color in age_colors.items():
        sub = g[g["age"]==age]
        axes[1].plot(sub["year"], sub["unemp_rate"], marker="o",
                     color=color, label=age.replace("Y",""), linewidth=2)
    axes[1].axvspan(2019.5, 2021.5, alpha=.15, color="grey", label="COVID-19")
    axes[1].set_title("Tasa media UE por grupo de edad")
    axes[1].set_xlabel("Año")
    axes[1].set_ylabel("Tasa (%)")
    axes[1].set_xticks(range(2016, 2026))
    axes[1].legend(frameon=False, title="Edad")
    axes[1].grid(axis="y", alpha=.3)

    _save_fig(fig, "03_temporal_evolution")

    # Guardar serie agregada como tabla
    series_yearly = (d.groupby("year", observed=True)["unemp_rate"]
                       .agg(["mean","median","std","count"]).round(2).reset_index())
    _save_csv(series_yearly, "03_temporal_series")


# ---------------------------------------------------------------------------
# 4. Análisis geográfico
# ---------------------------------------------------------------------------

def geographic_analysis(df: pd.DataFrame):
    log.info("4. Análisis geográfico (ranking países, variabilidad)")

    d = _disagg(df)
    d = d[d["geo_level"]=="country"]  # nivel país para ranking limpio

    # 4.1 Ranking de países por tasa media histórica
    rank = (d.groupby("country_code", observed=True)["unemp_rate"]
              .agg(["mean","std","count"]).round(2).reset_index()
              .sort_values("mean", ascending=False))
    _save_csv(rank, "04_country_ranking")

    fig, ax = plt.subplots(figsize=(8, 8))
    r = rank.sort_values("mean")
    bars = ax.barh(r["country_code"].astype(str), r["mean"],
                   xerr=r["std"], color="#7aa6c2",
                   error_kw=dict(ecolor="grey", capsize=2, alpha=.6))
    ax.set_xlabel("Tasa media 2016-2025 (%) — barras ± 1σ")
    ax.set_title("Ranking de países por tasa de desempleo juvenil "
                 "(cohortes desagregadas, nivel país)")
    ax.grid(axis="x", alpha=.3)
    for bar, m in zip(bars, r["mean"]):
        ax.text(m + 0.4, bar.get_y() + bar.get_height()/2,
                f"{m:.1f}", va="center", fontsize=7)
    _save_fig(fig, "04_country_ranking")

    # 4.2 Heatmap país × año
    pivot = (d.groupby(["country_code","year"], observed=True)["unemp_rate"]
               .mean().unstack("year"))
    # Ordenar países por la media histórica
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(pivot.values, cmap="RdYlBu_r", aspect="auto",
                   vmin=0, vmax=max(50, np.nanmax(pivot.values)))
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index.astype(str), fontsize=8)
    ax.set_title("Tasa media de desempleo juvenil por país × año (%)")
    ax.set_xlabel("Año")
    plt.colorbar(im, ax=ax, label="Tasa (%)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if np.isnan(val):
                continue
            color = "white" if val > 30 or val < 8 else "black"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    color=color, fontsize=6)
    _save_fig(fig, "04_country_year_heatmap")

    # 4.3 Variabilidad intra-país: rango entre NUTS-2 dentro de cada país
    nuts2 = df[df["geo_level"]=="nuts2"]
    nuts2 = _disagg(nuts2)
    intra = (nuts2.groupby("country_code", observed=True)["unemp_rate"]
                  .agg(["count","mean","std","min","max"]).round(2)
                  .assign(spread=lambda x: x["max"] - x["min"])
                  .reset_index().sort_values("spread", ascending=False))
    _save_csv(intra, "04_intra_country_spread")


# ---------------------------------------------------------------------------
# 5. Análisis demográfico: brecha de género y de edad
# ---------------------------------------------------------------------------

def demographic_analysis(df: pd.DataFrame):
    log.info("5. Análisis demográfico (brechas)")

    d = _disagg(df)
    d = d[d["geo_level"]=="country"]

    # 5.1 Brecha de género por país (F - M)
    pivot = (d.groupby(["country_code","sex"], observed=True)["unemp_rate"]
               .mean().unstack("sex"))
    pivot["gap"] = pivot["F"] - pivot["M"]
    pivot = pivot.sort_values("gap")

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#5a8a5c" if g < 0 else "#c75a4a" for g in pivot["gap"]]
    ax.barh(pivot.index.astype(str), pivot["gap"], color=colors)
    ax.axvline(0, color="black", linewidth=.7)
    ax.set_xlabel("Brecha de género: tasa Mujeres - tasa Hombres (puntos %)")
    ax.set_title("Brecha de género en desempleo juvenil (media 2016-2025)")
    ax.grid(axis="x", alpha=.3)
    _save_fig(fig, "05_gender_gap")

    _save_csv(pivot.round(2).reset_index(), "05_gender_gap")

    # 5.2 Brecha por edad (15-19 vs 25-29) por país
    pivot2 = (d.groupby(["country_code","age"], observed=True)["unemp_rate"]
                .mean().unstack("age"))
    if {"Y15-19","Y25-29"}.issubset(pivot2.columns):
        pivot2["gap_age"] = pivot2["Y15-19"] - pivot2["Y25-29"]
        pivot2 = pivot2.sort_values("gap_age", ascending=False)
        _save_csv(pivot2.round(2).reset_index(), "05_age_gap")


# ---------------------------------------------------------------------------
# 6. Agregados vs desagregados (justificación metodológica)
# ---------------------------------------------------------------------------

def aggregate_vs_disaggregate(df: pd.DataFrame):
    log.info("6. Agregados vs desagregados (justificación uso permisivo)")

    # Comparar: para cada (geo,year), ¿qué tan cerca está Total
    # de la media (sin ponderar) de Females y Males?
    sub = df[df["geo_level"]=="country"]
    wide = (sub.pivot_table(index=["geo","year","age"], columns="sex",
                            values="unemp_rate", observed=True)
              .reset_index())
    wide["simple_mean"] = (wide["F"] + wide["M"]) / 2
    wide["diff_T_vs_mean"] = wide["T"] - wide["simple_mean"]
    diff_stats = wide["diff_T_vs_mean"].describe().round(2)
    _save_csv(diff_stats.rename("value").rename_axis("metric").reset_index(),
              "06_T_minus_simplemean")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histograma de la diferencia
    s = wide["diff_T_vs_mean"].dropna()
    axes[0].hist(s, bins=60, color="#d49a6a", edgecolor="white")
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].axvline(s.mean(), color="#c75a4a", linestyle="--",
                    label=f"media={s.mean():.2f}")
    axes[0].set_title("Total − (F+M)/2  ≠ 0  →  hay ponderación poblacional")
    axes[0].set_xlabel("Diferencia (puntos porcentuales)")
    axes[0].legend(frameon=False)

    # Scatter F vs M para confirmar que están correlacionadas pero no idénticas
    s2 = wide.dropna(subset=["F","M"])
    axes[1].scatter(s2["F"], s2["M"], alpha=.25, s=6, color="#7aa6c2")
    lim = [0, max(s2["F"].max(), s2["M"].max())*1.05]
    axes[1].plot(lim, lim, color="black", linewidth=.7)
    axes[1].set_xlabel("Tasa mujeres (%)")
    axes[1].set_ylabel("Tasa hombres (%)")
    axes[1].set_title(f"Mujeres vs Hombres  (r={s2['F'].corr(s2['M']):.3f})")
    axes[1].set_xlim(lim); axes[1].set_ylim(lim)

    _save_fig(fig, "06_aggregate_vs_disaggregate")


# ---------------------------------------------------------------------------
# 7. Outliers
# ---------------------------------------------------------------------------

def outliers(df: pd.DataFrame):
    log.info("7. Detección de outliers")

    s = df["unemp_rate"].dropna()
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    out = df[df["unemp_rate"] > upper].copy()
    out_summary = pd.DataFrame({
        "metric": ["q1","q3","iqr","lower_fence","upper_fence",
                   "n_outliers_high","pct_outliers_high",
                   "max_observed","p99","p995"],
        "value": [round(q1,2), round(q3,2), round(iqr,2),
                  round(lower,2), round(upper,2),
                  len(out), round(100*len(out)/len(s),2),
                  round(s.max(),2),
                  round(s.quantile(.99),2),
                  round(s.quantile(.995),2)]
    })
    _save_csv(out_summary, "07_outliers_summary")

    # Top 30 outliers para revisión manual
    top = (out.sort_values("unemp_rate", ascending=False)
              .head(30)[["geo","country_code","sex","age","year","unemp_rate","flag_u","flag_b"]])
    _save_csv(top, "07_outliers_top30")

    # ¿Dónde se concentran los outliers? Tabla cruzada
    cross = (out.groupby(["country_code","sex","age"], observed=True)
                .size().rename("n").reset_index()
                .sort_values("n", ascending=False).head(30))
    _save_csv(cross, "07_outliers_by_group")


# ---------------------------------------------------------------------------
# 8. Correlaciones entre cohortes
# ---------------------------------------------------------------------------

def correlations(df: pd.DataFrame):
    log.info("8. Correlaciones entre cohortes y autocorrelación temporal")

    d = _disagg(df)
    d = d[d["geo_level"]=="country"]

    # Cohorte = sex_age, identificador de fila = (geo, year)
    d = d.assign(cohort=d["sex"].astype(str) + "_" + d["age"].astype(str))
    wide = d.pivot_table(index=["geo","year"], columns="cohort",
                          values="unemp_rate", observed=True)
    corr = wide.corr().round(3)
    _save_csv(corr.reset_index(), "08_cohort_correlation")

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index, fontsize=8)
    ax.set_title("Correlación entre cohortes (nivel país)")
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.values[i,j]:.2f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if abs(corr.values[i,j]) > 0.6 else "black")
    plt.colorbar(im, ax=ax, label="r")
    _save_fig(fig, "08_cohort_correlation")

    # Autocorrelación lag-1: para cada serie, correlación entre y_t y y_{t-1}
    lag = (d.sort_values(["geo","sex","age","year"])
             .groupby(["geo","sex","age"], observed=True)["unemp_rate"]
             .apply(lambda x: x.autocorr(lag=1))
             .dropna().describe().round(3))
    _save_csv(lag.rename("value").rename_axis("metric").reset_index(),
              "08_lag1_autocorrelation")


# ---------------------------------------------------------------------------
# 9. Comportamiento de los flags
# ---------------------------------------------------------------------------

def flag_analysis(df: pd.DataFrame):
    log.info("9. Distribución del target según flags")

    rows = []
    for fl in ["flag_u","flag_b","flag_d"]:
        with_f = df[df[fl]==1]["unemp_rate"].dropna()
        without = df[df[fl]==0]["unemp_rate"].dropna()
        rows.append({
            "flag": fl,
            "n_with": len(with_f),
            "mean_with":   round(with_f.mean(),2),
            "median_with": round(with_f.median(),2),
            "std_with":    round(with_f.std(),2),
            "n_without": len(without),
            "mean_without":   round(without.mean(),2),
            "median_without": round(without.median(),2),
            "std_without":    round(without.std(),2),
        })
    _save_csv(pd.DataFrame(rows), "09_flag_distribution_target")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, fl in zip(axes, ["flag_u","flag_b","flag_d"]):
        data = [df[df[fl]==v]["unemp_rate"].dropna() for v in [0,1]]
        bp = ax.boxplot(data, tick_labels=[f"{fl}=0", f"{fl}=1"],
                         patch_artist=True, showfliers=False)
        for patch, color in zip(bp["boxes"], ["#7aa6c2","#c75a4a"]):
            patch.set_facecolor(color); patch.set_alpha(.7)
        ax.set_title(f"Target según {fl}")
        ax.set_ylabel("Tasa (%)")
        ax.grid(axis="y", alpha=.3)
    _save_fig(fig, "09_flag_target_boxplots")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    log.info("="*60)
    log.info("EDA yth_empl_110 (modelable permisivo)")
    log.info("="*60)

    df = pd.read_parquet(DATA)
    log.info("Cargado: %d filas, %d cols", *df.shape)

    descriptive_stats(df)
    distribution_target(df)
    temporal_evolution(df)
    geographic_analysis(df)
    demographic_analysis(df)
    aggregate_vs_disaggregate(df)
    outliers(df)
    correlations(df)
    flag_analysis(df)

    log.info("EDA completado.")


if __name__ == "__main__":
    run()
