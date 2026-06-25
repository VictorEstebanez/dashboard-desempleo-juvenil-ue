"""
Comparación de transformaciones del target
===========================================

Antes de fijar una transformación para Ridge/RF/MLP, comparamos
empíricamente cuatro alternativas:

  • original  → y                  (tasa en %, escala 0-100)
  • log1p     → log(1 + y)         (comprime cola)
  • sqrt      → sqrt(y)            (más suave que log)
  • logit     → log(y / (100-y))   (natural para proporciones)

Criterios:
  - Skewness (cercanía a 0 = más simétrica)
  - Kurtosis (cercanía a 3 = más mesocúrtica)
  - Interpretabilidad del MAE/RMSE en la escala
"""

from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "yth_empl_110_modelable.parquet"
FIGS = ROOT / "reports" / "figures" / "preprocessing"
REPS = ROOT / "reports" / "tables" / "preprocessing"
FIGS.mkdir(parents=True, exist_ok=True)
REPS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("target_xform")

EPS = 0.5  # para evitar log(0) / logit(0) en valores exactos 0 ó 100


def transform_target(y: pd.Series, kind: str) -> pd.Series:
    if kind == "original":
        return y
    if kind == "log1p":
        return np.log1p(y)
    if kind == "sqrt":
        return np.sqrt(y)
    if kind == "logit":
        # Clip para evitar infinitos; el caso 100% es raro pero existe (1 obs)
        y_safe = np.clip(y, EPS, 100 - EPS)
        return np.log(y_safe / (100 - y_safe))
    raise ValueError(kind)


def run():
    df = pd.read_parquet(DATA)
    y = df["unemp_rate"].dropna()
    log.info("Analizando transformaciones sobre %d observaciones", len(y))

    transforms = ["original", "log1p", "sqrt", "logit"]
    rows = []
    for t in transforms:
        z = transform_target(y, t)
        rows.append({
            "transform": t,
            "min":  round(z.min(), 3),
            "max":  round(z.max(), 3),
            "mean": round(z.mean(), 3),
            "std":  round(z.std(), 3),
            "skew": round(skew(z), 3),
            "kurt": round(kurtosis(z), 3),  # excess kurtosis
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(REPS / "target_transform_comparison.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))

    # Figura: 4 paneles
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
    colors = ["#5a8a5c", "#d49a6a", "#7aa6c2", "#c75a4a"]
    for ax, t, c in zip(axes, transforms, colors):
        z = transform_target(y, t)
        ax.hist(z, bins=60, color=c, edgecolor="white")
        s = skew(z)
        ax.set_title(f"{t}\nskew={s:+.2f}")
        ax.axvline(z.mean(), color="black", linestyle="--", linewidth=.8)
    fig.suptitle("Distribución del target bajo distintas transformaciones",
                 fontsize=12, y=1.03)
    fig.tight_layout()
    out = FIGS / "target_transformations.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Figura -> %s", out.name)


if __name__ == "__main__":
    run()
