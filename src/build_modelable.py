"""
Construcción de los datasets modelables
========================================

A partir del dataset limpio (etl.py) este script genera DOS variantes:

  • PRINCIPAL — "permisivo":
      Mantiene todas las cohortes (incluidos los agregados de sexo
      sex=T y los rangos de edad acumulativos Y15-24, Y20-29, Y15-29).
      Los agregados se exponen al modelo mediante las variables
      indicadoras `is_aggregate_age` e `is_aggregate_sex`, dejando que
      sea el modelo quien aprenda cómo tratarlos.

      Justificación: Total ≠ Females + Males en tasas, porque las
      tasas se ponderan por la población activa correspondiente. El
      "leakage" temido en una primera versión es más débil de lo que
      parecía; sacrificar ~75 % de las filas a cambio era un coste
      excesivo para un PoC cuya prioridad es comparar Ridge, RF y MLP.

  • SECUNDARIA — "estricto":
      Sólo cohortes desagregadas (sex ∈ {F,M}, age ∈ {Y15-19, Y20-24,
      Y25-29}). Se mantiene como sanity check para el capítulo de
      evaluación de la memoria: si las tres familias de modelos llegan
      a conclusiones cualitativas similares en ambas variantes, la
      decisión metodológica gana solidez.

Criterios comunes a ambas variantes:

  C1. Sin agregados europeos (EU27_2020, EA20, …) — son redundantes
      con la agregación país-NUTS y romperían la jerarquía geográfica.
  C2. Series (geo × sex × age) con al menos 7 años observados sobre
      los 10 posibles (2016–2025). Garantiza histórico mínimo para
      validación temporal sin necesidad de imputar.
  C3. Flag `u` (baja fiabilidad) se MANTIENE como variable indicadora
      `flag_u`. No se filtra: filtrarlo eliminaría casi la mitad de
      los datos y la fiabilidad debe ser un input del modelo, no una
      decisión silenciosa del ETL.
"""

from pathlib import Path
import logging

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports" / "tables"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("dataset")

DISAGGREGATED_AGES = ["Y15-19", "Y20-24", "Y25-29"]
DISAGGREGATED_SEXES = ["F", "M"]
EUROPEAN_AGGREGATES = {"EU", "EA"}
MIN_YEARS_PER_SERIES = 7

COLS_MODEL = [
    # Identificación
    "geo", "country_code", "geo_level",
    "sex", "age", "year",
    # Indicadores estructurales (potenciales features)
    "is_aggregate_age", "is_aggregate_sex",
    # Indicadores de calidad (potenciales features)
    "flag_b", "flag_d", "flag_u",
    # Variable objetivo
    "unemp_rate",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _apply_common_filters(df: pd.DataFrame) -> pd.DataFrame:
    """C1 + C2: descarta agregados europeos y series con histórico corto."""
    # C1
    before = len(df)
    df = df[~df["country_code"].astype(str).isin(EUROPEAN_AGGREGATES)].copy()
    log.info("  C1 sin agregados europeos: %d -> %d filas", before, len(df))

    # C2
    coverage = (
        df.dropna(subset=["unemp_rate"])
          .groupby(["geo", "sex", "age"], observed=True)["year"]
          .nunique().rename("years_observed").reset_index()
    )
    valid = coverage[coverage["years_observed"] >= MIN_YEARS_PER_SERIES]
    before = len(df)
    df = df.merge(valid[["geo", "sex", "age"]],
                  on=["geo", "sex", "age"], how="inner")
    log.info("  C2 series con ≥%d años: %d -> %d filas",
             MIN_YEARS_PER_SERIES, before, len(df))
    return df


def _summary(df: pd.DataFrame, label: str) -> pd.DataFrame:
    return pd.DataFrame({
        "metric": [
            "rows_total", "rows_with_target", "pct_with_target",
            "series_count", "years_min", "years_max",
            "countries", "geos_total",
            "geos_country_level", "geos_nuts1", "geos_nuts2",
            "rows_aggregate_age", "rows_aggregate_sex",
            "rows_flag_u", "rows_flag_b",
        ],
        "value": [
            len(df),
            int(df["unemp_rate"].notna().sum()),
            round(100 * df["unemp_rate"].notna().mean(), 2),
            df.groupby(["geo", "sex", "age"], observed=True).ngroups,
            int(df["year"].min()),
            int(df["year"].max()),
            df["country_code"].nunique(),
            df["geo"].nunique(),
            df[df["geo_level"] == "country"]["geo"].nunique(),
            df[df["geo_level"] == "nuts1"]["geo"].nunique(),
            df[df["geo_level"] == "nuts2"]["geo"].nunique(),
            int(df["is_aggregate_age"].sum()),
            int(df["is_aggregate_sex"].sum()),
            int(df["flag_u"].sum()),
            int(df["flag_b"].sum()),
        ],
    }).assign(variant=label)


# ---------------------------------------------------------------------------
# Construcción de variantes
# ---------------------------------------------------------------------------

def build_permissive(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Variante principal del PoC: mantiene todas las cohortes."""
    log.info("Construyendo variante PERMISIVA (principal)")
    df = _apply_common_filters(df_clean)
    return df[COLS_MODEL].reset_index(drop=True)


def build_strict(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Variante de robustness: sólo cohortes desagregadas."""
    log.info("Construyendo variante ESTRICTA (robustness check)")
    df = df_clean[
        df_clean["sex"].isin(DISAGGREGATED_SEXES)
        & df_clean["age"].isin(DISAGGREGATED_AGES)
    ].copy()
    log.info("  Cohortes desagregadas: %d -> %d filas",
             len(df_clean), len(df))
    df = _apply_common_filters(df)
    return df[COLS_MODEL].reset_index(drop=True)


def run():
    src = DATA / "yth_empl_110_clean.parquet"
    log.info("Leyendo %s", src.name)
    df_clean = pd.read_parquet(src)
    log.info("Filas en dataset limpio: %d", len(df_clean))

    permissive = build_permissive(df_clean)
    strict = build_strict(df_clean)

    permissive.to_parquet(DATA / "yth_empl_110_modelable.parquet", index=False)
    permissive.to_csv(DATA / "yth_empl_110_modelable.csv", index=False)
    strict.to_parquet(DATA / "yth_empl_110_modelable_strict.parquet", index=False)
    strict.to_csv(DATA / "yth_empl_110_modelable_strict.csv", index=False)

    summary = pd.concat([
        _summary(permissive, "permissive_main"),
        _summary(strict,     "strict_robustness"),
    ], ignore_index=True)
    summary.to_csv(REPORTS / "modelable_summary.csv", index=False)

    log.info("\n%s", summary.pivot(index="metric", columns="variant",
                                    values="value").to_string())
    log.info("Datasets modelables guardados en %s", DATA)
    return permissive, strict, summary


if __name__ == "__main__":
    run()
