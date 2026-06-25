"""
Modelo 1 — Ridge regression (baseline interpretable)
=====================================================

Modelo lineal regularizado con:

  - ColumnTransformer del preprocesamiento (one-hot + target encoder
    + passthrough numérico).
  - TransformedTargetRegressor con log1p para entrenar en escala
    simétrica pero reportar métricas en puntos porcentuales (la
    inversa expm1 se aplica automáticamente al predecir).
  - StandardScaler tras el preprocesador (Ridge es sensible a la
    escala de los inputs).

Hiperparámetro:
  - alpha (fuerza de regularización L2). Se selecciona evaluando
    sobre VAL en un grid logarítmico; nunca se mira test durante
    la selección.

Salidas:
  - reports/models/ridge_metrics.csv               (train/val/test)
  - reports/models/ridge_alpha_search.csv          (curva de val)
  - reports/models/ridge_test_by_year.csv          (desglose)
  - reports/models/ridge_test_by_age.csv
  - reports/models/ridge_test_by_sex.csv
  - reports/models/ridge_test_by_geolevel.csv
  - reports/models/ridge_coefficients.csv          (interpretabilidad)
  - data/processed/ridge_pred_*.parquet            (predicciones)
  - figures/models/ridge_alpha_curve.png
  - figures/models/ridge_coefficients_top.png
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (mean_absolute_error,
                             root_mean_squared_error,
                             r2_score)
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
log = logging.getLogger("ridge")

TARGET = "unemp_rate"
FEATURE_COLS = [
    "country_code", "sex", "age", "geo_level", "geo",
    "year_idx", "covid_period", "covid_peak", "post_covid",
    "is_aggregate_age", "is_aggregate_sex",
    "flag_b", "flag_d", "flag_u",
]
ALPHAS = [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]


# ---------------------------------------------------------------------------
# Métricas (idénticas a baseline_naive.py para comparabilidad directa)
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred, label: str) -> dict:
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

def build_pipeline(alpha: float) -> Pipeline:
    """Pipeline completo: ColumnTransformer -> StandardScaler -> Ridge,
    todo envuelto en TransformedTargetRegressor(log1p)."""
    preproc = joblib.load(ROOT / "models" / "preprocessor.joblib")
    ridge = Ridge(alpha=alpha, random_state=42)
    inner = Pipeline([
        ("preproc", preproc),
        ("scaler", StandardScaler(with_mean=False)),  # outputs son sparse-friendly
        ("ridge", ridge),
    ])
    return TransformedTargetRegressor(regressor=inner,
                                       func=np.log1p,
                                       inverse_func=np.expm1)


# ---------------------------------------------------------------------------
# Alpha search (solo en val, nunca en test)
# ---------------------------------------------------------------------------

def search_alpha(train, val):
    log.info("Búsqueda de alpha sobre val (n=%d)", len(val))
    rows = []
    for a in ALPHAS:
        model = build_pipeline(a)
        model.fit(train[FEATURE_COLS], train[TARGET])

        y_tr = model.predict(train[FEATURE_COLS])
        y_va = model.predict(val[FEATURE_COLS])

        row = {
            "alpha": a,
            "MAE_train":  round(mean_absolute_error(train[TARGET], y_tr), 3),
            "RMSE_train": round(root_mean_squared_error(train[TARGET], y_tr), 3),
            "R2_train":   round(r2_score(train[TARGET], y_tr), 4),
            "MAE_val":    round(mean_absolute_error(val[TARGET], y_va), 3),
            "RMSE_val":   round(root_mean_squared_error(val[TARGET], y_va), 3),
            "R2_val":     round(r2_score(val[TARGET], y_va), 4),
        }
        rows.append(row)
        log.info("  alpha=%-8g | MAE_val=%.3f  RMSE_val=%.3f  R2_val=%.4f",
                 a, row["MAE_val"], row["RMSE_val"], row["R2_val"])

    df = pd.DataFrame(rows)
    df.to_csv(REPS / "ridge_alpha_search.csv", index=False)

    # Mejor alpha por RMSE_val
    best = df.loc[df["RMSE_val"].idxmin()]
    log.info("Alpha óptimo (RMSE val): %g  (RMSE_val=%.3f)",
             best["alpha"], best["RMSE_val"])
    return float(best["alpha"]), df


# ---------------------------------------------------------------------------
# Plot alpha curve
# ---------------------------------------------------------------------------

def plot_alpha_curve(df_search, best_alpha):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df_search["alpha"], df_search["RMSE_train"],
            marker="o", color="#7aa6c2", label="RMSE train")
    ax.plot(df_search["alpha"], df_search["RMSE_val"],
            marker="o", color="#c75a4a", label="RMSE val")
    ax.axvline(best_alpha, color="black", linestyle="--", linewidth=.8,
                label=f"alpha óptimo = {best_alpha:g}")
    ax.set_xscale("log")
    ax.set_xlabel("alpha (escala log)")
    ax.set_ylabel("RMSE (puntos porcentuales)")
    ax.set_title("Búsqueda de regularización Ridge")
    ax.legend(frameon=False)
    ax.grid(alpha=.3)
    fig.savefig(FIGS / "ridge_alpha_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Coeficientes (interpretabilidad)
# ---------------------------------------------------------------------------

def extract_coefficients(model: TransformedTargetRegressor):
    """Extrae los coeficientes y los pares con sus nombres de feature."""
    inner = model.regressor_  # Pipeline ya entrenado
    preproc = inner.named_steps["preproc"]
    feat_names = preproc.get_feature_names_out()
    coefs = inner.named_steps["ridge"].coef_
    intercept = inner.named_steps["ridge"].intercept_

    df = pd.DataFrame({
        "feature": feat_names,
        "coef_log_space": np.round(coefs, 5),
        "abs_coef": np.round(np.abs(coefs), 5),
    }).sort_values("abs_coef", ascending=False).reset_index(drop=True)

    df.attrs["intercept"] = float(intercept)
    return df, float(intercept)


def plot_top_coefficients(df_coefs, n=25):
    top = df_coefs.head(n).iloc[::-1]
    colors = ["#c75a4a" if c > 0 else "#5a8a5c" for c in top["coef_log_space"]]
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.barh(top["feature"], top["coef_log_space"], color=colors)
    ax.axvline(0, color="black", linewidth=.7)
    ax.set_xlabel("Coeficiente Ridge (escala log1p del target)")
    ax.set_title(f"Top {n} features por magnitud de coeficiente")
    ax.grid(axis="x", alpha=.3)
    fig.savefig(FIGS / "ridge_coefficients_top.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    log.info("Cargando splits")
    train = pd.read_parquet(DATA / "train.parquet")
    val   = pd.read_parquet(DATA / "val.parquet")
    test  = pd.read_parquet(DATA / "test.parquet")

    # 1. Buscar mejor alpha
    best_alpha, df_search = search_alpha(train, val)
    plot_alpha_curve(df_search, best_alpha)

    # 2. Entrenar modelo final con mejor alpha SOLO en train
    log.info("Entrenando modelo final con alpha=%g", best_alpha)
    final = build_pipeline(best_alpha)
    final.fit(train[FEATURE_COLS], train[TARGET])

    # 3. Evaluación en train/val/test
    metrics = []
    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        y_pred = final.predict(df[FEATURE_COLS])
        metrics.append(evaluate(df[TARGET].values, y_pred, split_name))
        # Guardar predicciones
        out = df[["geo","country_code","sex","age","year",TARGET]].copy()
        out["y_pred"] = y_pred
        out.to_parquet(DATA / f"ridge_pred_{split_name}.parquet", index=False)

    pd.DataFrame(metrics).to_csv(REPS / "ridge_metrics.csv", index=False)
    log.info("\n%s", pd.DataFrame(metrics).to_string(index=False))

    # 4. Desglose en TEST
    y_pred_test = final.predict(test[FEATURE_COLS])
    evaluate_by_subgroup(test, y_pred_test, "year").to_csv(
        REPS / "ridge_test_by_year.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "age").to_csv(
        REPS / "ridge_test_by_age.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "sex").to_csv(
        REPS / "ridge_test_by_sex.csv", index=False)
    evaluate_by_subgroup(test, y_pred_test, "geo_level").to_csv(
        REPS / "ridge_test_by_geolevel.csv", index=False)

    # 5. Coeficientes
    coefs, intercept = extract_coefficients(final)
    coefs.to_csv(REPS / "ridge_coefficients.csv", index=False)
    plot_top_coefficients(coefs)
    log.info("Intercepto (log space): %.4f", intercept)
    log.info("\nTop 15 coeficientes por magnitud:\n%s",
             coefs.head(15).to_string(index=False))

    # 6. Salvar modelo entero
    joblib.dump(final, ROOT / "models" / "ridge_model.joblib")
    log.info("Modelo guardado en %s", ROOT / "models" / "ridge_model.joblib")


if __name__ == "__main__":
    run()
