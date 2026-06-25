"""
Modelo 3 — MLP Regressor (sklearn)
====================================

Red neuronal multicapa con la implementación de sklearn como tercer
modelo del estudio comparativo. Se mantiene en sklearn (no PyTorch
todavía) siguiendo la recomendación del tutor:

  - Pipeline limpio y reutilizable,
  - Comparable directamente con Ridge y RF,
  - Sin embeddings personalizados (queda como mejora futura),
  - Tiempos de entrenamiento manejables.

Especificación según recomendaciones:
  - Escalado obligatorio tras preprocesado (StandardScaler).
  - early_stopping=True con n_iter_no_change=20 y max_iter=300.
  - batch_size=256.
  - random_state=42 fijo (MLP tiene alta varianza).

Comparación adicional sugerida por el tutor:
  - Cada arquitectura se entrena DOS veces, una sobre el target
    original y otra sobre log1p(target) usando
    TransformedTargetRegressor. Esto permite cuantificar si el MLP
    se beneficia o no de la transformación del target.

Output:
  - Búsqueda en grid de 8 configuraciones (2 arquitecturas × 2 alpha
    × 2 transformaciones del target).
  - Modelo final entrenado con la mejor config.
  - Métricas, desgloses, curva de loss.
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (mean_absolute_error,
                             root_mean_squared_error,
                             r2_score)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPS = ROOT / "reports" / "tables" / "models"
FIGS = ROOT / "reports" / "figures" / "models"
REPS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("mlp")

TARGET = "unemp_rate"
FEATURE_COLS = [
    "country_code", "sex", "age", "geo_level", "geo",
    "year_idx", "covid_period", "covid_peak", "post_covid",
    "is_aggregate_age", "is_aggregate_sex",
    "flag_b", "flag_d", "flag_u",
]

SEARCH_GRID = [
    {"hidden_layer_sizes": (64, 32),       "alpha": 1e-4, "use_log1p": False},
    {"hidden_layer_sizes": (64, 32),       "alpha": 1e-4, "use_log1p": True},
    {"hidden_layer_sizes": (64, 32),       "alpha": 1e-3, "use_log1p": False},
    {"hidden_layer_sizes": (64, 32),       "alpha": 1e-3, "use_log1p": True},
    {"hidden_layer_sizes": (128, 64, 32),  "alpha": 1e-4, "use_log1p": False},
    {"hidden_layer_sizes": (128, 64, 32),  "alpha": 1e-4, "use_log1p": True},
    {"hidden_layer_sizes": (128, 64, 32),  "alpha": 1e-3, "use_log1p": False},
    {"hidden_layer_sizes": (128, 64, 32),  "alpha": 1e-3, "use_log1p": True},
]


# ---------------------------------------------------------------------------
# Métricas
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


def evaluate_by_subgroup(df, y_pred, group):
    df = df.copy()
    df["y_pred"] = y_pred
    df["abs_err"] = np.abs(df[TARGET] - df["y_pred"])
    df["sq_err"]  = (df[TARGET] - df["y_pred"]) ** 2
    return (df.groupby(group, observed=True)
              .agg(n=("abs_err","size"),
                   MAE=("abs_err","mean"),
                   RMSE=("sq_err", lambda x: np.sqrt(x.mean())),
                   bias=("y_pred", lambda x: (x - df.loc[x.index, TARGET]).mean()))
              .round(3).reset_index())


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_pipeline(hidden_layer_sizes, alpha, use_log1p):
    preproc = joblib.load(ROOT / "models" / "preprocessor.joblib")
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        verbose=False,
    )
    inner = Pipeline([
        ("preproc", preproc),
        ("scaler", StandardScaler(with_mean=False)),
        ("mlp", mlp),
    ])
    if use_log1p:
        return TransformedTargetRegressor(regressor=inner,
                                           func=np.log1p,
                                           inverse_func=np.expm1)
    return inner


def get_mlp(model):
    """Extrae el MLP entrenado del pipeline (con o sin TransformedTargetRegressor)."""
    if isinstance(model, TransformedTargetRegressor):
        return model.regressor_.named_steps["mlp"]
    return model.named_steps["mlp"]


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def search_hparams(train, val):
    log.info("Grid MLP (%d configuraciones)", len(SEARCH_GRID))
    rows = []
    for cfg in SEARCH_GRID:
        tag = (f"hl={cfg['hidden_layer_sizes']} alpha={cfg['alpha']:.0e} "
               f"log1p={cfg['use_log1p']}")
        log.info("  %s", tag)
        model = build_pipeline(**cfg)
        model.fit(train[FEATURE_COLS], train[TARGET])

        y_tr = model.predict(train[FEATURE_COLS])
        y_va = model.predict(val[FEATURE_COLS])
        mlp = get_mlp(model)

        row = {
            "hidden_layer_sizes": str(cfg["hidden_layer_sizes"]),
            "alpha": cfg["alpha"],
            "use_log1p": cfg["use_log1p"],
            "n_iter": int(mlp.n_iter_),
            "best_val_score": round(float(mlp.best_validation_score_), 4)
                              if getattr(mlp, "best_validation_score_", None) is not None
                              else None,
            "MAE_train":  round(mean_absolute_error(train[TARGET], y_tr), 3),
            "RMSE_train": round(root_mean_squared_error(train[TARGET], y_tr), 3),
            "R2_train":   round(r2_score(train[TARGET], y_tr), 4),
            "MAE_val":    round(mean_absolute_error(val[TARGET], y_va), 3),
            "RMSE_val":   round(root_mean_squared_error(val[TARGET], y_va), 3),
            "R2_val":     round(r2_score(val[TARGET], y_va), 4),
        }
        rows.append(row)
        log.info("    n_iter=%d  MAE_val=%.3f  RMSE_val=%.3f  R2_val=%.4f",
                 row["n_iter"], row["MAE_val"], row["RMSE_val"], row["R2_val"])

    df = pd.DataFrame(rows)
    df.to_csv(REPS / "mlp_hparam_search.csv", index=False)

    best_idx = df["RMSE_val"].idxmin()
    best_cfg = SEARCH_GRID[best_idx]
    log.info("Mejor configuración: %s (RMSE_val=%.3f)",
             best_cfg, df.iloc[best_idx]["RMSE_val"])

    # Resumen específico de la comparación log1p vs no
    log.info("\nComparación log1p vs original (resumen):")
    pivot = (df.groupby(["hidden_layer_sizes","alpha","use_log1p"])
                ["RMSE_val"].mean().unstack("use_log1p"))
    pivot.columns = [f"log1p={c}" for c in pivot.columns]
    pivot["delta"] = (pivot["log1p=True"] - pivot["log1p=False"]).round(3)
    log.info("\n%s", pivot.round(3).to_string())
    pivot.to_csv(REPS / "mlp_log1p_comparison.csv")

    return best_cfg, df


# ---------------------------------------------------------------------------
# Loss curve plot
# ---------------------------------------------------------------------------

def plot_loss_curve(model, label: str):
    mlp = get_mlp(model)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mlp.loss_curve_, color="#5a8a5c", label="loss (train interno)")
    if hasattr(mlp, "validation_scores_") and mlp.validation_scores_:
        ax2 = ax.twinx()
        ax2.plot(mlp.validation_scores_, color="#c75a4a", label="R² val interno")
        ax2.set_ylabel("R² (val interno 10%)", color="#c75a4a")
        ax2.tick_params(axis="y", colors="#c75a4a")
    ax.set_xlabel("Época")
    ax.set_ylabel("Loss (MSE)", color="#5a8a5c")
    ax.tick_params(axis="y", colors="#5a8a5c")
    ax.set_title(f"Curva de entrenamiento MLP  —  {label}\n"
                  f"Convergencia tras {mlp.n_iter_} épocas")
    fig.tight_layout()
    fig.savefig(FIGS / "mlp_loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

def run():
    log.info("Cargando splits")
    train = pd.read_parquet(DATA / "train.parquet")
    val   = pd.read_parquet(DATA / "val.parquet")
    test  = pd.read_parquet(DATA / "test.parquet")

    # 1. Grid search
    best_cfg, _ = search_hparams(train, val)

    # 2. Modelo final
    log.info("Entrenando modelo final: %s", best_cfg)
    final = build_pipeline(**best_cfg)
    final.fit(train[FEATURE_COLS], train[TARGET])

    # 3. Métricas en splits
    metrics = []
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        y_pred = final.predict(df[FEATURE_COLS])
        metrics.append(evaluate(df[TARGET].values, y_pred, split_name))
        out = df[["geo","country_code","sex","age","year",TARGET]].copy()
        out["y_pred"] = y_pred
        out.to_parquet(DATA / f"mlp_pred_{split_name}.parquet", index=False)

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(REPS / "mlp_metrics.csv", index=False)
    log.info("\n%s", metrics_df.to_string(index=False))

    # 4. Desglose en test
    y_pred_test = final.predict(test[FEATURE_COLS])
    evaluate_by_subgroup(test, y_pred_test, "year").to_csv(
        REPS / "mlp_test_by_year.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "age").to_csv(
        REPS / "mlp_test_by_age.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "sex").to_csv(
        REPS / "mlp_test_by_sex.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "geo_level").to_csv(
        REPS / "mlp_test_by_geolevel.csv", index=False)

    # 5. Curva de loss
    label = (f"hl={best_cfg['hidden_layer_sizes']} "
             f"alpha={best_cfg['alpha']:.0e} "
             f"log1p={best_cfg['use_log1p']}")
    plot_loss_curve(final, label)

    mlp = get_mlp(final)
    diag = {
        "hidden_layer_sizes": str(best_cfg["hidden_layer_sizes"]),
        "alpha": best_cfg["alpha"],
        "use_log1p": best_cfg["use_log1p"],
        "n_iter_final": int(mlp.n_iter_),
        "best_val_score": (round(float(mlp.best_validation_score_), 4)
                           if getattr(mlp, "best_validation_score_", None) is not None
                           else None),
        "n_layers": mlp.n_layers_,
        "n_outputs": mlp.n_outputs_,
    }
    pd.DataFrame([diag]).to_csv(REPS / "mlp_final_config.csv", index=False)
    log.info("Config final: %s", diag)


if __name__ == "__main__":
    run()
