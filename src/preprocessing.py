"""
Preprocesamiento para modelado
===============================

A partir del dataset modelable permisivo, construye:

  1. Features adicionales temporales:
        - year_idx     = year - 2016         (tendencia normalizada)
        - covid_period = 1 si year >= 2020   (régimen pandémico)
        - covid_peak   = 1 si year in {2020,2021}
        - post_covid   = 1 si year >= 2022

  2. Split temporal ESTRICTO (sin shuffle):
        - train: 2016 - 2022    (7 años, ~70%)
        - val  : 2023           (1 año, ~10%, hyperparam tuning)
        - test : 2024 - 2025    (2 años, ~20%, evaluación final)

  3. ColumnTransformer para sklearn:
        - OneHot: country_code (33), sex (3), age (6), geo_level (3)
        - TargetEncoder: geo (~371 cats — demasiado para one-hot)
        - Passthrough: numéricas + flags + indicadores temporales

Los splits y el preprocessor (sin fit) se persisten para que cualquier
script de modelado los reutilice tal cual y garantice reproducibilidad.

Importante: el preprocessor se construye AQUÍ pero se hace FIT sólo
dentro de los pipelines de cada modelo, usando exclusivamente train.
Esto evita data leakage por TargetEncoder.
"""

from __future__ import annotations

import logging
from pathlib import Path
import joblib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_IN = ROOT / "data" / "processed" / "yth_empl_110_modelable.parquet"
DATA_OUT = ROOT / "data" / "processed"
REPS = ROOT / "reports" / "tables" / "preprocessing"
DATA_OUT.mkdir(parents=True, exist_ok=True)
REPS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("preproc")


# ---------------------------------------------------------------------------
# Splits temporales
# ---------------------------------------------------------------------------

TRAIN_YEARS = list(range(2016, 2023))   # 2016-2022 inclusive
VAL_YEARS   = [2023]
TEST_YEARS  = [2024, 2025]

TARGET = "unemp_rate"

# Columnas por tipo de transformación
CATEGORICAL_ONEHOT = ["country_code", "sex", "age", "geo_level"]
CATEGORICAL_TARGET = ["geo"]
NUMERIC_PASSTHROUGH = [
    "year_idx",
    "covid_period", "covid_peak", "post_covid",
    "is_aggregate_age", "is_aggregate_sex",
    "flag_b", "flag_d", "flag_u",
]


# ---------------------------------------------------------------------------
# Funciones
# ---------------------------------------------------------------------------

def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Añade indicadores temporales recomendados por el tutor."""
    df = df.copy()
    df["year_idx"]     = (df["year"] - 2016).astype("int16")
    df["covid_period"] = (df["year"] >= 2020).astype("int8")
    df["covid_peak"]   = df["year"].isin([2020, 2021]).astype("int8")
    df["post_covid"]   = (df["year"] >= 2022).astype("int8")
    return df


def split_temporal(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split estricto por año. NO shuffle."""
    df = df.dropna(subset=[TARGET]).copy()  # sólo filas con target observado

    train = df[df["year"].isin(TRAIN_YEARS)].reset_index(drop=True)
    val   = df[df["year"].isin(VAL_YEARS)].reset_index(drop=True)
    test  = df[df["year"].isin(TEST_YEARS)].reset_index(drop=True)

    log.info("Split temporal:")
    log.info("  TRAIN %s : %d filas  (%.1f%%)", TRAIN_YEARS, len(train),
             100*len(train)/(len(train)+len(val)+len(test)))
    log.info("  VAL   %s : %d filas  (%.1f%%)", VAL_YEARS, len(val),
             100*len(val)/(len(train)+len(val)+len(test)))
    log.info("  TEST  %s : %d filas  (%.1f%%)", TEST_YEARS, len(test),
             100*len(test)/(len(train)+len(val)+len(test)))
    return {"train": train, "val": val, "test": test}


def build_preprocessor() -> ColumnTransformer:
    """Construye el ColumnTransformer sin fit."""
    return ColumnTransformer(
        transformers=[
            ("onehot",
             OneHotEncoder(drop="first", handle_unknown="ignore",
                           sparse_output=False),
             CATEGORICAL_ONEHOT),
            ("target_enc",
             TargetEncoder(target_type="continuous", smooth="auto",
                           random_state=42),
             CATEGORICAL_TARGET),
            ("passthrough", "passthrough", NUMERIC_PASSTHROUGH),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def run():
    log.info("Cargando %s", DATA_IN.name)
    df = pd.read_parquet(DATA_IN)
    log.info("Filas: %d", len(df))

    df = add_temporal_features(df)
    splits = split_temporal(df)

    # Persistir splits
    for name, sub in splits.items():
        out = DATA_OUT / f"{name}.parquet"
        sub.to_parquet(out, index=False)
        log.info("Guardado %s (%d filas)", out.name, len(sub))

    # Construir preprocessor (SIN fit aún)
    preproc = build_preprocessor()
    joblib.dump(preproc, ROOT / "models" / "preprocessor.joblib")
    log.info("Preprocessor (sin fit) guardado en preprocessor.joblib")

    # Resumen para el report
    summary = pd.DataFrame({
        "split": ["train", "val", "test"],
        "years": [str(TRAIN_YEARS), str(VAL_YEARS), str(TEST_YEARS)],
        "rows": [len(splits["train"]), len(splits["val"]), len(splits["test"])],
        "mean_y": [round(splits[s][TARGET].mean(), 2)
                   for s in ["train","val","test"]],
        "median_y": [round(splits[s][TARGET].median(), 2)
                     for s in ["train","val","test"]],
        "std_y": [round(splits[s][TARGET].std(), 2)
                  for s in ["train","val","test"]],
    })
    summary.to_csv(REPS / "split_summary.csv", index=False)
    log.info("\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    run()
