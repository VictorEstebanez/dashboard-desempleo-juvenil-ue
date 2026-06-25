"""
Baseline ingenuo — Naive Regional Mean
=======================================

Para cada fila (geo, sex, age, year) en val/test, predice la MEDIA
histórica de la cohorte (geo, sex, age) calculada sobre los años de
TRAIN exclusivamente.

Fallback jerárquico (cuando una cohorte de val/test no tiene
historia en train):
    1. media de (country_code, sex, age) en train
    2. media de (sex, age) en train
    3. media global en train

Justificación metodológica (esencial para la memoria):
  - Sin este baseline, cualquier RF parecerá "bueno" simplemente
    porque memoriza el efecto país (≥ 50 % de la varianza está en
    el factor geográfico, según el EDA).
  - El naive regional mean fija el listón en "qué tan bueno es
    asumir que cada cohorte se queda donde estaba históricamente".
  - Los modelos deben superar este baseline en MAE y RMSE para
    poder afirmar que aportan valor predictivo más allá de la
    memoria geográfica.

NO usa información del futuro: las medias se calculan exclusivamente
con TRAIN (2016-2022) y se aplican congeladas a VAL (2023) y TEST
(2024-2025).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPS = ROOT / "reports" / "tables" / "models"
REPS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("naive")

TARGET = "unemp_rate"


# ---------------------------------------------------------------------------
# Lookup tables (fitted on TRAIN only)
# ---------------------------------------------------------------------------

class NaiveRegionalMean:
    """Baseline jerárquico. Compatible con la convención fit/predict."""

    def __init__(self):
        self.lookup_geo: dict = {}
        self.lookup_country: dict = {}
        self.lookup_sex_age: dict = {}
        self.global_mean: float | None = None

    def fit(self, df_train: pd.DataFrame) -> "NaiveRegionalMean":
        # Nivel 1 — (geo, sex, age)
        self.lookup_geo = (
            df_train.groupby(["geo", "sex", "age"], observed=True)[TARGET]
                    .mean().to_dict()
        )
        # Nivel 2 — (country_code, sex, age)
        self.lookup_country = (
            df_train.groupby(["country_code", "sex", "age"], observed=True)[TARGET]
                    .mean().to_dict()
        )
        # Nivel 3 — (sex, age)
        self.lookup_sex_age = (
            df_train.groupby(["sex", "age"], observed=True)[TARGET]
                    .mean().to_dict()
        )
        # Nivel 4 — global
        self.global_mean = float(df_train[TARGET].mean())

        log.info("Tablas fit: geo-sex-age=%d, country-sex-age=%d, sex-age=%d",
                 len(self.lookup_geo), len(self.lookup_country),
                 len(self.lookup_sex_age))
        return self

    def _predict_one(self, geo, country, sex, age) -> tuple[float, int]:
        """Devuelve (predicción, nivel_usado). Nivel 1=geo, 4=global."""
        key1 = (geo, sex, age)
        if key1 in self.lookup_geo:
            return self.lookup_geo[key1], 1
        key2 = (country, sex, age)
        if key2 in self.lookup_country:
            return self.lookup_country[key2], 2
        key3 = (sex, age)
        if key3 in self.lookup_sex_age:
            return self.lookup_sex_age[key3], 3
        return self.global_mean, 4

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        preds = np.empty(len(df))
        levels = np.empty(len(df), dtype=np.int8)
        for i, row in enumerate(df.itertuples(index=False)):
            p, lvl = self._predict_one(row.geo, row.country_code,
                                       row.sex, row.age)
            preds[i] = p
            levels[i] = lvl
        return preds, levels


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def evaluate(y_true, y_pred, label: str) -> dict:
    return {
        "split": label,
        "n": int(len(y_true)),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "bias": round(float((y_pred - y_true).mean()), 3),
    }


def evaluate_by_subgroup(df: pd.DataFrame, y_pred: np.ndarray,
                          group: str | list[str]) -> pd.DataFrame:
    df = df.copy()
    df["y_pred"] = y_pred
    df["abs_err"] = np.abs(df[TARGET] - df["y_pred"])
    df["sq_err"]  = (df[TARGET] - df["y_pred"]) ** 2

    g = df.groupby(group, observed=True).agg(
        n=("abs_err", "size"),
        MAE=("abs_err", "mean"),
        RMSE=("sq_err", lambda x: np.sqrt(x.mean())),
        bias=("y_pred", lambda x: (x - df.loc[x.index, TARGET]).mean()),
    ).round(3).reset_index()
    return g


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    log.info("Cargando splits")
    train = pd.read_parquet(DATA / "train.parquet")
    val   = pd.read_parquet(DATA / "val.parquet")
    test  = pd.read_parquet(DATA / "test.parquet")

    model = NaiveRegionalMean().fit(train)

    metrics = []
    fallback_use = {}

    for split_name, df in [("train", train), ("val", val), ("test", test)]:
        y_pred, levels = model.predict(df)
        m = evaluate(df[TARGET].values, y_pred, split_name)
        metrics.append(m)
        # ¿Cuántas predicciones usaron qué nivel de fallback?
        unique, counts = np.unique(levels, return_counts=True)
        fallback_use[split_name] = {int(u): int(c) for u, c in zip(unique, counts)}

        # Salvar predicciones para análisis posterior
        out = df[["geo","country_code","sex","age","year",TARGET]].copy()
        out["y_pred"] = y_pred
        out["fallback_level"] = levels
        out.to_parquet(DATA / f"naive_pred_{split_name}.parquet", index=False)

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(REPS / "naive_metrics.csv", index=False)
    log.info("\n%s", metrics_df.to_string(index=False))

    with open(REPS / "naive_fallback_usage.json", "w") as f:
        json.dump(fallback_use, f, indent=2)
    log.info("Fallback usage: %s", fallback_use)

    # Desglose por subgrupo en test (lo más relevante)
    y_pred_test, _ = model.predict(test)
    by_year     = evaluate_by_subgroup(test, y_pred_test, "year")
    by_age      = evaluate_by_subgroup(test, y_pred_test, "age")
    by_sex      = evaluate_by_subgroup(test, y_pred_test, "sex")
    by_geolevel = evaluate_by_subgroup(test, y_pred_test, "geo_level")

    by_year.to_csv(REPS / "naive_test_by_year.csv", index=False)
    by_age.to_csv(REPS / "naive_test_by_age.csv", index=False)
    by_sex.to_csv(REPS / "naive_test_by_sex.csv", index=False)
    by_geolevel.to_csv(REPS / "naive_test_by_geolevel.csv", index=False)

    log.info("\nDesglose TEST por año:\n%s", by_year.to_string(index=False))
    log.info("\nDesglose TEST por edad:\n%s", by_age.to_string(index=False))
    log.info("\nDesglose TEST por nivel geográfico:\n%s",
             by_geolevel.to_string(index=False))


if __name__ == "__main__":
    run()
