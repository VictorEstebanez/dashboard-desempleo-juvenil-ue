"""
Modelo 2 — Random Forest Regressor
====================================

Random Forest para capturar las relaciones no lineales y las
interacciones que Ridge no puede modelar:

  - Interacciones país × año (algunos países rompen la tendencia
    global descendente identificada por Ridge).
  - Brecha de género bimodal (Europa meridional vs. Bálticos).
  - Comportamiento heterogéneo entre cohortes de edad jóvenes.

Diferencias respecto a Ridge:
  - SIN transformación del target (RF es robusto a la asimetría).
  - SIN escalado de features (los árboles no lo necesitan).
  - Grid hiperparamétrico pequeño pero significativo:
      n_estimators fijo en 300 para el search
      min_samples_leaf ∈ {1, 5}
      max_features    ∈ {"sqrt", 0.5}
      4 combinaciones.
  - Modelo final reentrenado con n_estimators=500 y oob_score=True.

Monitorización (recomendación del tutor):
  - Profundidad media y máxima de los árboles.
  - Número total de hojas (proxy de capacidad de memorización).

Interpretabilidad:
  - PERMUTATION IMPORTANCE sobre val (no impurity importance, que
    sesga categóricas de alta cardinalidad como `geo`).
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (mean_absolute_error,
                             root_mean_squared_error,
                             r2_score)
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPS = ROOT / "reports" / "tables" / "models"
FIGS = ROOT / "reports" / "figures" / "models"
REPS.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("rf")

TARGET = "unemp_rate"
FEATURE_COLS = [
    "country_code", "sex", "age", "geo_level", "geo",
    "year_idx", "covid_period", "covid_peak", "post_covid",
    "is_aggregate_age", "is_aggregate_sex",
    "flag_b", "flag_d", "flag_u",
]

SEARCH_GRID = [
    {"min_samples_leaf": 1, "max_features": "sqrt"},
    {"min_samples_leaf": 1, "max_features": 0.5},
    {"min_samples_leaf": 5, "max_features": "sqrt"},
    {"min_samples_leaf": 5, "max_features": 0.5},
]


# ---------------------------------------------------------------------------
# Métricas (idénticas a los modelos anteriores)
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

def build_pipeline(n_estimators: int, min_samples_leaf: int,
                    max_features, oob_score: bool = False) -> Pipeline:
    preproc = joblib.load(ROOT / "models" / "preprocessor.joblib")
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        oob_score=oob_score,
    )
    return Pipeline([("preproc", preproc), ("rf", rf)])


# ---------------------------------------------------------------------------
# Hyperparameter search
# ---------------------------------------------------------------------------

def search_hparams(train, val):
    log.info("Grid search RF (%d combinaciones, n_estimators=300)",
             len(SEARCH_GRID))
    rows = []
    for cfg in SEARCH_GRID:
        log.info("  cfg=%s", cfg)
        model = build_pipeline(n_estimators=300, **cfg)
        model.fit(train[FEATURE_COLS], train[TARGET])

        y_tr = model.predict(train[FEATURE_COLS])
        y_va = model.predict(val[FEATURE_COLS])
        row = {
            **cfg,
            "MAE_train":  round(mean_absolute_error(train[TARGET], y_tr), 3),
            "RMSE_train": round(root_mean_squared_error(train[TARGET], y_tr), 3),
            "R2_train":   round(r2_score(train[TARGET], y_tr), 4),
            "MAE_val":    round(mean_absolute_error(val[TARGET], y_va), 3),
            "RMSE_val":   round(root_mean_squared_error(val[TARGET], y_va), 3),
            "R2_val":     round(r2_score(val[TARGET], y_va), 4),
        }
        rows.append(row)
        log.info("    MAE_val=%.3f RMSE_val=%.3f R2_val=%.4f "
                 "(train R2=%.4f → val R2=%.4f, gap=%.3f)",
                 row["MAE_val"], row["RMSE_val"], row["R2_val"],
                 row["R2_train"], row["R2_val"],
                 row["R2_train"] - row["R2_val"])

    df = pd.DataFrame(rows)
    df.to_csv(REPS / "rf_hparam_search.csv", index=False)

    best = df.loc[df["RMSE_val"].idxmin()]
    log.info("Mejor configuración: min_samples_leaf=%d max_features=%s "
             "(RMSE_val=%.3f)", int(best["min_samples_leaf"]),
             best["max_features"], best["RMSE_val"])
    return best, df


# ---------------------------------------------------------------------------
# Tree complexity diagnostics
# ---------------------------------------------------------------------------

def tree_diagnostics(model: Pipeline):
    rf = model.named_steps["rf"]
    depths = [t.get_depth() for t in rf.estimators_]
    leaves = [t.get_n_leaves() for t in rf.estimators_]
    diag = {
        "n_trees": len(rf.estimators_),
        "depth_mean": round(float(np.mean(depths)), 2),
        "depth_median": int(np.median(depths)),
        "depth_max": int(np.max(depths)),
        "leaves_mean": round(float(np.mean(leaves)), 1),
        "leaves_max": int(np.max(leaves)),
        "leaves_total": int(np.sum(leaves)),
    }
    return diag


# ---------------------------------------------------------------------------
# Permutation importance
# ---------------------------------------------------------------------------

def compute_permutation_importance(model: Pipeline, val: pd.DataFrame):
    log.info("Calculando permutation importance sobre val "
             "(%d filas, 10 repeticiones)", len(val))
    r = permutation_importance(
        model, val[FEATURE_COLS], val[TARGET],
        n_repeats=10, random_state=42, n_jobs=-1,
        scoring="neg_root_mean_squared_error",
    )
    # importance = pérdida en RMSE al permutar la feature (más alto = más importante).
    # Con scoring=neg_root_mean_squared_error, r.importances_mean ya es positivo
    # cuando permutar la feature empeora el score (es decir, cuando la feature
    # es importante). NO renegar.
    df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_mean": np.round(r.importances_mean, 4),
        "importance_std":  np.round(r.importances_std, 4),
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


def plot_permutation_importance(df_imp, n=14):
    df_imp = df_imp.iloc[:n].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(df_imp["feature"], df_imp["importance_mean"],
            xerr=df_imp["importance_std"],
            color="#5a8a5c", error_kw=dict(ecolor="grey", capsize=2, alpha=.7))
    ax.set_xlabel("Caída de RMSE al permutar (val)  ↑ = más importante")
    ax.set_title("Permutation importance — Random Forest")
    ax.grid(axis="x", alpha=.3)
    fig.savefig(FIGS / "rf_permutation_importance.png", dpi=150,
                 bbox_inches="tight")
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
    best, _ = search_hparams(train, val)

    # 2. Modelo final: n_estimators=500 + oob_score=True con mejor cfg
    log.info("Entrenando modelo final: n_estimators=500, "
             "min_samples_leaf=%d, max_features=%s, oob_score=True",
             int(best["min_samples_leaf"]), best["max_features"])
    final = build_pipeline(
        n_estimators=500,
        min_samples_leaf=int(best["min_samples_leaf"]),
        max_features=best["max_features"],
        oob_score=True,
    )
    final.fit(train[FEATURE_COLS], train[TARGET])
    log.info("OOB R² (sobre train): %.4f",
             final.named_steps["rf"].oob_score_)

    # 3. Métricas en splits
    metrics = []
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        y_pred = final.predict(df[FEATURE_COLS])
        metrics.append(evaluate(df[TARGET].values, y_pred, split_name))
        out = df[["geo","country_code","sex","age","year",TARGET]].copy()
        out["y_pred"] = y_pred
        out.to_parquet(DATA / f"rf_pred_{split_name}.parquet", index=False)

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(REPS / "rf_metrics.csv", index=False)
    log.info("\n%s", metrics_df.to_string(index=False))

    # 4. Diagnóstico de complejidad
    diag = tree_diagnostics(final)
    diag["oob_R2"] = round(float(final.named_steps["rf"].oob_score_), 4)
    pd.DataFrame([diag]).to_csv(REPS / "rf_tree_diagnostics.csv", index=False)
    log.info("Diagnóstico de árboles: %s", diag)

    # 5. Desglose en test
    y_pred_test = final.predict(test[FEATURE_COLS])
    evaluate_by_subgroup(test, y_pred_test, "year").to_csv(
        REPS / "rf_test_by_year.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "age").to_csv(
        REPS / "rf_test_by_age.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "sex").to_csv(
        REPS / "rf_test_by_sex.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "geo_level").to_csv(
        REPS / "rf_test_by_geolevel.csv", index=False)

    # 6. Permutation importance
    imp = compute_permutation_importance(final, val)
    imp.to_csv(REPS / "rf_permutation_importance.csv", index=False)
    plot_permutation_importance(imp)
    log.info("\nTop 10 permutation importance:\n%s",
             imp.head(10).to_string(index=False))

    # 7. Salvar modelo
    joblib.dump(final, ROOT / "models" / "rf_model.joblib")
    log.info("Modelo guardado en %s", ROOT / "models" / "rf_model.joblib")


if __name__ == "__main__":
    run()
