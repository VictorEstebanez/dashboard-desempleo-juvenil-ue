"""data_loader.py — Capa de carga de datos del dashboard.

Únicas funciones que tocan disco en ejecución. Todas están cacheadas con
``st.cache_data`` (los datos son pequeños: ~3 MB), de modo que los artefactos
de ``data/processed/`` se leen una sola vez por sesión y las consultas
derivadas (tasas por cohorte/año, diccionarios de nombres, dominio de color)
se memorizan.

Requiere que ``scripts/prepare_dashboard_data.py`` se haya ejecutado antes.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import streamlit as st

import config


# ---------------------------------------------------------------------------
# Artefactos base
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_dashboard_df() -> pd.DataFrame:
    """DataFrame principal (datos reales + predicciones + nombres legibles)."""
    if not config.PROC_PARQUET.exists():
        raise FileNotFoundError(
            f"No existe {config.PROC_PARQUET}. Ejecuta primero "
            "`python scripts/prepare_dashboard_data.py`."
        )
    return pd.read_parquet(config.PROC_PARQUET)


@st.cache_data(show_spinner=False)
def load_geojson() -> dict:
    """GeoJSON de NUTS-2 ya reproyectado a EPSG:4326."""
    with config.PROC_GEOJSON.open(encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def load_eu_reference() -> pd.DataFrame:
    """Media UE-27 por sexo × edad × año."""
    return pd.read_parquet(config.PROC_EU_REF)


@st.cache_data(show_spinner=False)
def load_country_stats() -> pd.DataFrame:
    """Dispersión intra-país y tasa nacional por país × sexo × edad × año."""
    return pd.read_parquet(config.PROC_COUNTRY_STATS)


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    """Métricas globales de los 4 modelos (MAE/RMSE/R²/bias) por partición."""
    return pd.read_csv(config.RAW_COMPARISON)


# ---------------------------------------------------------------------------
# Consultas derivadas (memorizadas)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def rates_for(sex: str, age: str, year: int) -> dict[str, float]:
    """Tasa de desempleo por código NUTS-2 para una cohorte/año dados.

    Se usa para colorear el mapa. Devuelve {NUTS_ID: tasa}.
    """
    df = load_dashboard_df()
    sub = df[
        (df["sex"] == sex)
        & (df["age"] == age)
        & (df["year"] == year)
        & (df["geo_level"] == "nuts2")
    ]
    return dict(zip(sub["geo"].astype(str), sub["unemp_rate"].astype(float)))


@st.cache_data(show_spinner=False)
def color_domain() -> tuple[float, float]:
    """Dominio (vmin, vmax) FIJO para el coroplético.

    Se fija con el percentil 98 de las tasas NUTS-2 (redondeado al alza) para
    que la escala de color sea comparable entre años —misma intensidad = misma
    tasa— sin que un puñado de valores extremos (p. ej. Ceuta/Melilla) aplane
    el resto del gradiente.
    """
    df = load_dashboard_df()
    n2 = df[df["geo_level"] == "nuts2"]["unemp_rate"]
    vmax = float(np.ceil(n2.quantile(0.98)))
    return 0.0, vmax


@st.cache_data(show_spinner=False)
def nuts2_options() -> list[tuple[str, str, str]]:
    """Lista (código, nombre, país) de las NUTS-2 con datos, para el selector.

    Ordenada por país y código.
    """
    df = load_dashboard_df()
    n2 = (
        df[df["geo_level"] == "nuts2"][["geo", "geo_name", "country_code"]]
        .drop_duplicates()
        .sort_values(["country_code", "geo"])
    )
    return [
        (str(g), str(n), str(c))
        for g, n, c in n2.itertuples(index=False, name=None)
    ]


@st.cache_data(show_spinner=False)
def geo_names() -> dict[str, str]:
    """Diccionario código -> nombre legible (todos los niveles)."""
    df = load_dashboard_df()
    return dict(zip(df["geo"].astype(str), df["geo_name"].astype(str)))


@st.cache_data(show_spinner=False)
def geo_country_names() -> dict[str, str]:
    """Diccionario código de entidad -> nombre de país (en español)."""
    df = load_dashboard_df()
    g2cc = dict(zip(df["geo"].astype(str), df["country_code"].astype(str)))
    return {
        geo: config.COUNTRY_NAMES_ES.get(cc, cc) for geo, cc in g2cc.items()
    }


@st.cache_data(show_spinner=False)
def geo_country_code_map() -> dict[str, str]:
    """Diccionario código de entidad -> código de país (p. ej. ES61 -> ES)."""
    df = load_dashboard_df()
    return dict(zip(df["geo"].astype(str), df["country_code"].astype(str)))


@st.cache_data(show_spinner=False)
def country_name_map() -> dict[str, str]:
    """Diccionario código de país -> nombre de país (en español)."""
    df = load_dashboard_df()
    codes = df["country_code"].astype(str).unique()
    return {cc: config.COUNTRY_NAMES_ES.get(cc, cc) for cc in codes}
