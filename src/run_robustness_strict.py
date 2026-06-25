"""
Robustness check — Modelos sobre dataset estricto
==================================================

Repetición del estudio comparativo (naive, Ridge, RF, MLP) sobre la
variante ESTRICTA del dataset modelable (12.884 filas, sólo cohortes
desagregadas), reservada en la fase ETL como sanity check
metodológico.

Principios del check (importantes para la honestidad metodológica):

  1. NO se rehace hyperparam search. Se reutilizan las
     configuraciones "ganadoras" identificadas en el estudio
     principal sobre el dataset permisivo:
       - Ridge: alpha=100, log1p
       - RF:    n_estimators=500, min_samples_leaf=1,
                max_features="sqrt", oob_score=True
       - MLP:   hl=(128,64,32), alpha=1e-4, batch=256,
                log1p=True, early_stopping
     Rehacer el grid sobre el estricto introduciría un sesgo
     selectivo que falsearía la comparación.

  2. Mismas features, mismo preprocessor, mismas semillas.

  3. Mismo split temporal estricto: 2016-2022 / 2023 / 2024-2025.

  4. Se reporta el ranking de modelos en test y se compara con el
     obtenido en el estudio principal. Si el ranking se mantiene,
     las conclusiones son robustas al criterio de inclusión de
     cohortes agregadas.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error,
                             root_mean_squared_error,
                             r2_score)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "src"
sys.path.insert(0, str(SCRIPTS))

# Reutilizamos sólo el baseline naive (la clase es la misma) y la
# definición de las features temporales / split.
from baseline_naive import NaiveRegionalMean  # noqa: E402
from preprocessing import add_temporal_features, TRAIN_YEARS, VAL_YEARS, TEST_YEARS  # noqa: E402

DATA_IN = ROOT / "data" / "processed" / "yth_empl_110_modelable_strict.parquet"
DATA_OUT = ROOT / "data" / "processed" / "strict"
REPS = ROOT / "reports" / "tables" / "robustness"
FIGS = ROOT / "reports" / "figures" / "robustness"
for p in (DATA_OUT, REPS, FIGS):
    p.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("robustness")

TARGET = "unemp_rate"
FEATURE_COLS = [
    "country_code", "sex", "age", "geo_level", "geo",
    "year_idx", "covid_period", "covid_peak", "post_covid",
    "is_aggregate_age", "is_aggregate_sex",
    "flag_b", "flag_d", "flag_u",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred, label):
    return {
        "split": label,
        "n": int(len(y_true)),
        "MAE":  round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2":   round(float(r2_score(y_true, y_pred)), 4),
        "bias": round(float((y_pred - y_true).mean()), 3),
    }


def load_preprocessor():
    """Carga el ColumnTransformer (sin fit) ya construido."""
    return joblib.load(ROOT / "models" / "preprocessor.joblib")


# ---------------------------------------------------------------------------
# Pipelines con configuraciones ganadoras
# ---------------------------------------------------------------------------

def make_ridge():
    inner = Pipeline([
        ("preproc", load_preprocessor()),
        ("scaler", StandardScaler(with_mean=False)),
        ("ridge", Ridge(alpha=100, random_state=42)),
    ])
    return TransformedTargetRegressor(regressor=inner,
                                       func=np.log1p, inverse_func=np.expm1)


def make_rf():
    return Pipeline([
        ("preproc", load_preprocessor()),
        ("rf", RandomForestRegressor(
            n_estimators=500, min_samples_leaf=1, max_features="sqrt",
            max_depth=None, n_jobs=-1, random_state=42, oob_score=True,
        )),
    ])


def make_mlp():
    inner = Pipeline([
        ("preproc", load_preprocessor()),
        ("scaler", StandardScaler(with_mean=False)),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu", solver="adam",
            alpha=1e-4, batch_size=256, learning_rate_init=1e-3,
            max_iter=300, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=20,
            random_state=42, verbose=False,
        )),
    ])
    return TransformedTargetRegressor(regressor=inner,
                                       func=np.log1p, inverse_func=np.expm1)


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------

def split_temporal(df):
    df = df.dropna(subset=[TARGET]).copy()
    return {
        "train": df[df["year"].isin(TRAIN_YEARS)].reset_index(drop=True),
        "val":   df[df["year"].isin(VAL_YEARS)].reset_index(drop=True),
        "test":  df[df["year"].isin(TEST_YEARS)].reset_index(drop=True),
    }


def fit_and_eval(name, model_fn, splits):
    log.info("Entrenando %s sobre dataset estricto", name)
    model = model_fn()
    model.fit(splits["train"][FEATURE_COLS], splits["train"][TARGET])

    rows = []
    for split_name, df in splits.items():
        y_pred = model.predict(df[FEATURE_COLS])
        m = evaluate(df[TARGET].values, y_pred, split_name)
        m["model"] = name
        rows.append(m)
        log.info("  %s | %s: MAE=%.3f RMSE=%.3f R²=%.4f bias=%+.3f",
                 name, split_name, m["MAE"], m["RMSE"], m["R2"], m["bias"])

    return rows, model


def fit_naive(splits):
    log.info("Entrenando naive sobre dataset estricto")
    model = NaiveRegionalMean().fit(splits["train"])
    rows = []
    for split_name, df in splits.items():
        y_pred, _ = model.predict(df)
        m = evaluate(df[TARGET].values, y_pred, split_name)
        m["model"] = "naive"
        rows.append(m)
        log.info("  naive | %s: MAE=%.3f RMSE=%.3f R²=%.4f bias=%+.3f",
                 split_name, m["MAE"], m["RMSE"], m["R2"], m["bias"])
    return rows


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def run():
    log.info("="*60)
    log.info("ROBUSTNESS CHECK — Dataset estricto")
    log.info("="*60)

    df = pd.read_parquet(DATA_IN)
    log.info("Dataset estricto: %d filas, %d cols", *df.shape)

    df = add_temporal_features(df)
    splits = split_temporal(df)

    for name, s in splits.items():
        log.info("  %s: %d filas (mean target = %.2f)",
                 name, len(s), s[TARGET].mean())
        s.to_parquet(DATA_OUT / f"{name}.parquet", index=False)

    # Naive
    all_rows = fit_naive(splits)

    # Ridge / RF / MLP
    for name, fn in [("ridge", make_ridge),
                      ("rf",    make_rf),
                      ("mlp",   make_mlp)]:
        rows, _ = fit_and_eval(name, fn, splits)
        all_rows.extend(rows)

    metrics = pd.DataFrame(all_rows)[
        ["model","split","n","MAE","RMSE","R2","bias"]]
    metrics.to_csv(REPS / "strict_all_models.csv", index=False)

    log.info("\n=== MÉTRICAS ESTRICTO ===\n%s",
             metrics.to_string(index=False))

    # ---- Comparativa permisivo vs estricto ----
    log.info("\n=== COMPARATIVA PERMISIVO vs ESTRICTO (test) ===")
    permissive = pd.read_csv(ROOT / "reports" / "tables" / "models" /
                              "comparison_all_models.csv")
    permissive = permissive[permissive.split == "test"].copy()
    permissive["variant"] = "permissive"

    strict = metrics[metrics.split == "test"].copy()
    strict["variant"] = "strict"

    comp = pd.concat([permissive, strict], ignore_index=True)[
        ["model","variant","n","MAE","RMSE","R2","bias"]]
    comp.to_csv(REPS / "comparison_permissive_vs_strict.csv", index=False)

    # Pivot para visualización compacta
    pivot = comp.pivot(index="model", columns="variant",
                       values=["MAE","RMSE","R2","bias"])
    pivot = pivot.loc[["naive","ridge","rf","mlp"]]
    log.info("\n%s", pivot.round(3).to_string())

    # Ranking en cada variante
    log.info("\n=== RANKINGS POR R² EN TEST ===")
    for variant in ["permissive", "strict"]:
        sub = comp[comp.variant == variant].sort_values("R2", ascending=False)
        ranking = " > ".join(f"{r.model}(R²={r.R2:.3f})"
                              for r in sub.itertuples())
        log.info("  %s : %s", variant, ranking)

    # ---- Figura ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    models = ["naive","ridge","rf","mlp"]
    x = np.arange(len(models))
    width = 0.38

    for ax, metric, title, ylim in [
        (axes[0], "MAE",  "MAE en test (pp)", None),
        (axes[1], "RMSE", "RMSE en test (pp)", None),
        (axes[2], "R2",   "R² en test", (0, 0.85)),
    ]:
        vals_p = [comp[(comp.model==m)&(comp.variant=="permissive")].iloc[0][metric]
                  for m in models]
        vals_s = [comp[(comp.model==m)&(comp.variant=="strict")].iloc[0][metric]
                  for m in models]
        b1 = ax.bar(x - width/2, vals_p, width, label="Permisivo (50k)",
                     color="#7aa6c2")
        b2 = ax.bar(x + width/2, vals_s, width, label="Estricto (13k)",
                     color="#c75a4a")
        ax.set_xticks(x); ax.set_xticklabels(models)
        ax.set_title(title)
        ax.grid(axis="y", alpha=.3)
        ax.legend(frameon=False, loc="best", fontsize=9)
        if ylim: ax.set_ylim(ylim)
        for bars, vals in [(b1, vals_p), (b2, vals_s)]:
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height() + (max(vals_p+vals_s)*0.015),
                        f"{v:.3f}", ha="center", fontsize=8)

    fig.suptitle("Robustness check: permisivo (50.048) vs estricto (12.884)",
                 y=1.03, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGS / "permissive_vs_strict.png", dpi=150,
                 bbox_inches="tight")
    plt.close(fig)
    log.info("Figura guardada: figures/robustness/permissive_vs_strict.png")


if __name__ == "__main__":
    run()
