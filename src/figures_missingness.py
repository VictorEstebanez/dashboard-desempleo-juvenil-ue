"""
Figuras del análisis de missingness — yth_empl_110
===================================================

Genera figuras para la memoria del TFM mostrando cómo se distribuyen
los valores ausentes y los flags de calidad de Eurostat a lo largo
de varias dimensiones (año, país, sexo × edad, nivel geográfico).

No imputa nada: el objetivo es entender *antes* de decidir la
estrategia de tratamiento.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "yth_empl_110_clean.parquet"
REPORTS = ROOT / "reports" / "tables"
FIGS = ROOT / "reports" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig_missing_by_year_geolevel(df: pd.DataFrame, out: Path):
    """Evolución del missingness por año y nivel geográfico."""
    g = (
        df.assign(missing=df["unemp_rate"].isna().astype(int))
          .groupby(["year", "geo_level"], observed=True)["missing"]
          .mean().mul(100).unstack()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    g.plot(ax=ax, marker="o")
    ax.set_ylabel("% de filas sin valor")
    ax.set_xlabel("Año")
    ax.set_title("Evolución del missingness por nivel geográfico (2016–2025)")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.grid(axis="y", alpha=.3)
    ax.legend(title="Nivel", frameon=False)
    fig.savefig(out)
    plt.close(fig)


def fig_missing_by_country(df: pd.DataFrame, out: Path, top_n: int = 20):
    """Top países por % de NA (agrupando todas las regiones dentro)."""
    g = (
        df.assign(missing=df["unemp_rate"].isna().astype(int))
          .groupby("country_code", observed=True)
          .agg(rows=("missing", "size"), missing=("missing", "sum"))
    )
    g["pct"] = 100 * g["missing"] / g["rows"]
    g = g[g["rows"] > 100]  # eliminar agregados europeos pequeños
    g = g.sort_values("pct", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(7, 6))
    bars = ax.barh(g.index.astype(str), g["pct"], color="#c75a4a")
    ax.set_xlabel("% de filas sin valor")
    ax.set_title(f"Top {top_n} países por % de missingness en yth_empl_110")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    for bar, pct in zip(bars, g["pct"]):
        ax.text(pct + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f} %", va="center", fontsize=8)
    ax.grid(axis="x", alpha=.3)
    fig.savefig(out)
    plt.close(fig)


def fig_missing_sex_age_heatmap(df: pd.DataFrame, out: Path):
    """Heatmap de % missingness por sexo y grupo de edad — sólo NUTS-2."""
    nuts2 = df[df["geo_level"] == "nuts2"]
    pivot = (
        nuts2.assign(missing=nuts2["unemp_rate"].isna().astype(int))
             .groupby(["sex", "age"], observed=True)["missing"]
             .mean().mul(100).unstack("age")
    )
    age_order = ["Y15-19", "Y20-24", "Y25-29", "Y15-24", "Y20-29", "Y15-29"]
    pivot = pivot[age_order].loc[["F", "M", "T"]]

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    im = ax.imshow(pivot.values, cmap="RdYlBu_r", vmin=0, vmax=80, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=0)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(["Mujeres", "Hombres", "Total"])
    ax.set_title("% de missingness por sexo × edad (sólo regiones NUTS-2)")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            color = "white" if val > 40 else "black"
            ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                    color=color, fontsize=9)
    plt.colorbar(im, ax=ax, label="% NA")
    fig.savefig(out)
    plt.close(fig)


def fig_flag_distribution(df: pd.DataFrame, out: Path):
    """Distribución de flags de calidad (b, d, u y combinaciones)."""
    flag = df["flag"].astype(str).replace("", "(sin flag)")
    counts = flag.value_counts()
    pct = (100 * counts / counts.sum()).round(2)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(counts.index, counts.values,
                  color=["#7aa6c2" if v == "(sin flag)" else "#d49a6a"
                         for v in counts.index])
    ax.set_ylabel("Nº de observaciones")
    ax.set_title("Distribución de flags de calidad (Eurostat)")
    ax.grid(axis="y", alpha=.3)
    for bar, c, p in zip(bars, counts.values, pct):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 800,
                f"{c:,}\n({p}%)", ha="center", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.18)
    fig.savefig(out)
    plt.close(fig)


def fig_coverage_per_series(df: pd.DataFrame, out: Path):
    """¿Cuántas observaciones (de 10 posibles) tiene cada serie temporal
    (geo × sex × age)? Sirve para decidir filtros mínimos."""
    g = (
        df.dropna(subset=["unemp_rate"])
          .groupby(["geo", "sex", "age"], observed=True)["year"]
          .nunique()
    )
    fig, ax = plt.subplots(figsize=(7, 3.6))
    counts = g.value_counts().sort_index()
    bars = ax.bar(counts.index, counts.values, color="#5a8a5c")
    ax.set_xlabel("Años con observación (de 10 posibles, 2016–2025)")
    ax.set_ylabel("Nº de series (geo × sex × age)")
    ax.set_title("Cobertura temporal por serie")
    ax.set_xticks(range(0, 11))
    for bar, c in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 30,
                f"{c}", ha="center", fontsize=8)
    ax.grid(axis="y", alpha=.3)
    fig.savefig(out)
    plt.close(fig)


def run():
    df = pd.read_parquet(DATA)

    fig_missing_by_year_geolevel(df, FIGS / "01_missing_by_year_geolevel.png")
    fig_missing_by_country(df,       FIGS / "02_missing_by_country.png")
    fig_missing_sex_age_heatmap(df,  FIGS / "03_missing_sex_age_heatmap.png")
    fig_flag_distribution(df,        FIGS / "04_flag_distribution.png")
    fig_coverage_per_series(df,      FIGS / "05_coverage_per_series.png")

    print("Figuras generadas en:", FIGS)
    for p in sorted(FIGS.glob("*.png")):
        print(" -", p.name)


if __name__ == "__main__":
    run()
