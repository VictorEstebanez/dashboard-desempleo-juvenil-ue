"""
ETL — yth_empl_110 (Youth unemployment rate by NUTS 2 region, Eurostat)
=======================================================================

Trabajo Fin de Máster (Tipo 2 — Desarrollo Software)
"Análisis y estimación del desempleo juvenil en la UE
 mediante técnicas de aprendizaje automático y datos abiertos de Eurostat"

Este módulo encapsula la fase Extract – Transform – Load del pipeline:
    1. Lectura del fichero original de Eurostat.
    2. Selección y renombrado de columnas (eliminación de redundancia).
    3. Tipado correcto de las variables.
    4. Análisis (no imputación) de los valores ausentes y de los flags
       de calidad (b = ruptura serial, d = definición distinta,
       u = baja fiabilidad).
    5. Construcción de un dataset analítico limpio listo para EDA y
       para los modelos posteriores (Ridge / RandomForest / MLP).

El dataset resultante se guarda en formato Parquet (eficiente) y CSV
(inspección manual). Toda la trazabilidad se vuelca en reports/.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "yth_empl_110$defaultview_linear_2_0.csv"
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "tables"

DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("etl")

# Columnas que conservamos del fichero original (códigos cortos, no etiquetas)
KEEP_COLS = ["geo", "sex", "age", "TIME_PERIOD", "OBS_VALUE", "OBS_FLAG"]

# Mapas legibles para reporting (las etiquetas se reconstruyen al final)
SEX_LABEL = {"F": "Females", "M": "Males", "T": "Total"}
AGE_LABEL = {
    "Y15-19": "15-19",
    "Y20-24": "20-24",
    "Y25-29": "25-29",
    "Y15-24": "15-24",
    "Y20-29": "20-29",
    "Y15-29": "15-29",
}

# Edades y sexos "desagregados" (no agregados). Útiles para evitar
# redundancia y leakage si más adelante decidimos modelar sólo sobre
# cohortes mutuamente excluyentes.
DISAGGREGATED_AGES = ["Y15-19", "Y20-24", "Y25-29"]
DISAGGREGATED_SEXES = ["F", "M"]


# ---------------------------------------------------------------------------
# Funciones ETL
# ---------------------------------------------------------------------------

def extract(path: Path = SRC) -> pd.DataFrame:
    """Carga el CSV original de Eurostat sin modificaciones."""
    log.info("Extract: leyendo %s", path.name)
    df = pd.read_csv(path, low_memory=False)
    log.info("Shape original: %s", df.shape)
    return df


def transform(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Limpieza estructural.

    - Selecciona las columnas útiles (descarta etiquetas duplicadas,
      `freq`, `unit` y `CONF_STATUS` constantes / vacías).
    - Renombra `TIME_PERIOD` -> `year`, `OBS_VALUE` -> `unemp_rate`,
      `OBS_FLAG` -> `flag`.
    - Verifica que efectivamente las columnas descartadas son constantes
      o redundantes (defensive programming).
    """
    log.info("Transform: comprobaciones de consistencia")

    # ---- 1. Comprobaciones defensivas --------------------------------------
    assert df_raw["freq"].nunique() == 1 and df_raw["freq"].iloc[0] == "A", \
        "freq deja de ser constante 'A' — revisar dataset"
    assert df_raw["unit"].nunique() == 1 and df_raw["unit"].iloc[0] == "PC", \
        "unit deja de ser constante 'PC' — revisar dataset"
    assert df_raw["CONF_STATUS"].notna().sum() == 0, \
        "CONF_STATUS contiene valores — revisar"

    # ---- 2. Selección y renombrado -----------------------------------------
    df = df_raw[KEEP_COLS].copy()
    df = df.rename(columns={
        "TIME_PERIOD": "year",
        "OBS_VALUE":   "unemp_rate",
        "OBS_FLAG":    "flag",
    })

    # ---- 3. Tipos correctos ------------------------------------------------
    df["year"] = df["year"].astype("int16")
    df["unemp_rate"] = pd.to_numeric(df["unemp_rate"], errors="coerce")
    df["flag"] = df["flag"].fillna("").astype("category")
    for c in ["geo", "sex", "age"]:
        df[c] = df[c].astype("category")

    log.info("Tipos finales:\n%s", df.dtypes.to_string())
    return df


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Añade columnas derivadas útiles para EDA y modelado.

    - `flag_b`, `flag_d`, `flag_u`: descomposición binaria de los flags
      multi-letra (p.ej. 'bdu' -> b=1, d=1, u=1).
    - `is_aggregate_age`, `is_aggregate_sex`: marca cruces agregados
      (Y15-24, Y20-29, Y15-29 ; sex=Total). Útil para construir más
      adelante un subset sin redundancia.
    - `geo_level`: 'country' (códigos de 2 letras) vs 'region'
      (códigos NUTS-2, longitud > 2).
    """
    log.info("Enrich: columnas derivadas (flags binarios, agregados, nivel geo)")

    # Flags binarios
    flag_str = df["flag"].astype(str)
    df["flag_b"] = flag_str.str.contains("b").astype("int8")  # break in series
    df["flag_d"] = flag_str.str.contains("d").astype("int8")  # definition differs
    df["flag_u"] = flag_str.str.contains("u").astype("int8")  # low reliability

    # Agregados
    df["is_aggregate_age"] = (~df["age"].isin(DISAGGREGATED_AGES)).astype("int8")
    df["is_aggregate_sex"] = (~df["sex"].isin(DISAGGREGATED_SEXES)).astype("int8")

    # Nivel geográfico (country code = 2 chars en Eurostat;
    # NUTS-1 = 3 chars; NUTS-2 = 4 chars)
    geo_len = df["geo"].astype(str).str.len()
    df["geo_level"] = np.where(
        geo_len == 2, "country",
        np.where(geo_len == 3, "nuts1", "nuts2")
    )
    df["geo_level"] = df["geo_level"].astype("category")
    df["country_code"] = df["geo"].astype(str).str[:2].astype("category")

    return df


# ---------------------------------------------------------------------------
# Reporting: análisis de missingness (sin imputar)
# ---------------------------------------------------------------------------

def report_missingness(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Construye varios cortes del missingness para analizarlo en profundidad.

    Devuelve un dict con DataFrames listos para guardar en CSV y para
    citar en la memoria.
    """
    log.info("Reporting: análisis de missingness")

    df = df.copy()
    df["missing"] = df["unemp_rate"].isna().astype("int8")
    df["low_rel"] = df["flag_u"]

    out: dict[str, pd.DataFrame] = {}

    # 1) Global
    n = len(df)
    n_miss = int(df["missing"].sum())
    n_lowrel = int((df["flag_u"] == 1).sum())
    out["00_global"] = pd.DataFrame({
        "metric": [
            "rows_total", "rows_missing", "pct_missing",
            "rows_low_reliability_u", "pct_low_reliability_u",
            "rows_break_b", "pct_break_b",
        ],
        "value": [
            n, n_miss, round(100 * n_miss / n, 2),
            n_lowrel, round(100 * n_lowrel / n, 2),
            int(df["flag_b"].sum()), round(100 * df["flag_b"].sum() / n, 2),
        ],
    })

    # 2) Por año
    out["01_by_year"] = (
        df.groupby("year", observed=True)
          .agg(rows=("missing", "size"),
               missing=("missing", "sum"),
               low_rel=("low_rel", "sum"))
          .assign(pct_missing=lambda d: (100 * d["missing"] / d["rows"]).round(2),
                  pct_low_rel=lambda d: (100 * d["low_rel"] / d["rows"]).round(2))
          .reset_index()
    )

    # 3) Por nivel geográfico
    out["02_by_geo_level"] = (
        df.groupby("geo_level", observed=True)
          .agg(rows=("missing", "size"),
               missing=("missing", "sum"))
          .assign(pct_missing=lambda d: (100 * d["missing"] / d["rows"]).round(2))
          .reset_index()
    )

    # 4) Por país (agregando todas las regiones NUTS dentro)
    out["03_by_country"] = (
        df.groupby("country_code", observed=True)
          .agg(rows=("missing", "size"),
               missing=("missing", "sum"),
               low_rel=("low_rel", "sum"))
          .assign(pct_missing=lambda d: (100 * d["missing"] / d["rows"]).round(2),
                  pct_low_rel=lambda d: (100 * d["low_rel"] / d["rows"]).round(2))
          .reset_index()
          .sort_values("pct_missing", ascending=False)
    )

    # 5) Por (sexo, edad)
    out["04_by_sex_age"] = (
        df.groupby(["sex", "age"], observed=True)
          .agg(rows=("missing", "size"),
               missing=("missing", "sum"))
          .assign(pct_missing=lambda d: (100 * d["missing"] / d["rows"]).round(2))
          .reset_index()
          .sort_values("pct_missing", ascending=False)
    )

    # 6) Distribución de flags
    out["05_flag_counts"] = (
        df["flag"].value_counts(dropna=False)
          .rename_axis("flag").reset_index(name="count")
          .assign(pct=lambda d: (100 * d["count"] / d["count"].sum()).round(2))
    )

    # 7) Cross-tab missingness sólo en NUTS-2 (para entender la sparsity regional)
    nuts2 = df[df["geo_level"] == "nuts2"]
    out["06_nuts2_by_sex_age"] = (
        nuts2.groupby(["sex", "age"], observed=True)
             .agg(rows=("missing", "size"),
                  missing=("missing", "sum"))
             .assign(pct_missing=lambda d: (100 * d["missing"] / d["rows"]).round(2))
             .reset_index()
             .sort_values("pct_missing", ascending=False)
    )

    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run():
    log.info("=" * 60)
    log.info("ETL yth_empl_110  —  comienzo")
    log.info("=" * 60)

    df_raw = extract()
    df = transform(df_raw)
    df = enrich(df)

    # ---- Análisis missingness ---------------------------------------------
    reports = report_missingness(df)
    for name, table in reports.items():
        out_path = REPORT_DIR / f"missing_{name}.csv"
        table.to_csv(out_path, index=False)
        log.info("Reporte guardado: %s  (%d filas)", out_path.name, len(table))

    # ---- Persistencia del dataset limpio ----------------------------------
    parquet_path = DATA_DIR / "yth_empl_110_clean.parquet"
    csv_path = DATA_DIR / "yth_empl_110_clean.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    log.info("Dataset limpio: %s  (%d filas, %d columnas)",
             parquet_path.name, df.shape[0], df.shape[1])

    # ---- Resumen final por consola ----------------------------------------
    glob = reports["00_global"]
    log.info("\n%s", glob.to_string(index=False))
    log.info("ETL terminada correctamente.")
    return df, reports


if __name__ == "__main__":
    run()
