"""model_compare.py — Panel de comparación de modelos (paso 3d).

Para la serie seleccionada (región × sexo × edad):

* gráfico con las predicciones de los cuatro modelos (Naïve, Ridge, Random
  Forest, MLP) superpuestas sobre el valor real, con las bandas train/val/test;
* tabla de error absoluto por año para cada modelo (métricas locales);
* resumen del MAE local global y en test, para coronar el mejor modelo *en esa
  serie concreta* (que puede diferir del ganador global, Random Forest).

El RF se dibuja en trazo continuo (modelo de referencia) y el resto discontinuo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from dashboard.panels._common import add_split_bands


def _series(df: pd.DataFrame, geo: str, sex: str, age: str) -> pd.DataFrame:
    """Serie real + predicciones de la región, reindexada al rango de años."""
    s = (
        df[(df["geo"] == geo) & (df["sex"] == sex) & (df["age"] == age)]
        .sort_values("year")
        .set_index("year")
    )
    if s.empty:
        return s
    full = pd.RangeIndex(config.YEAR_MIN, config.YEAR_MAX + 1, name="year")
    return s.reindex(full)


def render_figure(
    df: pd.DataFrame, geo: str, sex: str, age: str, *, show_bands: bool = True
) -> go.Figure | None:
    """Gráfico real vs 4 modelos. Devuelve None si la serie no tiene datos."""
    s = _series(df, geo, sex, age)
    if s.empty or s["unemp_rate"].notna().sum() == 0:
        return None

    geo_name = (
        s["geo_name"].dropna().iloc[0] if s["geo_name"].notna().any() else geo
    )
    years = s.index.to_numpy()

    fig = go.Figure()
    if show_bands:
        add_split_bands(fig)

    # Valor real (trazo grueso oscuro)
    fig.add_trace(go.Scatter(
        x=years, y=s["unemp_rate"], name="Real", mode="lines+markers",
        line=dict(color="#111111", width=3.5), marker=dict(size=7),
        connectgaps=False, hovertemplate="Real: %{y:.1f}%<extra></extra>",
    ))

    # Predicciones de los cuatro modelos
    for m in config.MODELS:
        is_best = m == config.BEST_MODEL
        fig.add_trace(go.Scatter(
            x=years, y=s[config.PRED_COLS[m]],
            name=config.MODEL_LABELS[m], mode="lines+markers",
            line=dict(
                color=config.MODEL_COLORS[m],
                width=2.6 if is_best else 1.8,
                dash="solid" if is_best else "dash",
            ),
            marker=dict(size=5),
            connectgaps=False,
            hovertemplate=f"{config.MODEL_LABELS[m]}: %{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>{geo_name}</b> ({geo}) · "
                 f"{config.SEX_LABELS[sex]} · {config.AGE_LABELS[age]} años",
            font=dict(size=15),
        ),
        xaxis=dict(
            title="Año", dtick=1,
            range=[config.YEAR_MIN - 0.5, config.YEAR_MAX + 0.5],
        ),
        yaxis=dict(title="Tasa de desempleo (%)", rangemode="tozero"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0),
        margin=dict(t=60, b=50, l=60, r=20),
        template="plotly_white",
        height=440,
    )
    return fig


def local_error_table(
    df: pd.DataFrame, geo: str, sex: str, age: str
) -> pd.DataFrame | None:
    """Tabla de error absoluto por año (|predicción − real|) por modelo."""
    s = _series(df, geo, sex, age)
    if s.empty or s["unemp_rate"].notna().sum() == 0:
        return None
    mask = s["unemp_rate"].notna().to_numpy()
    real = s["unemp_rate"].to_numpy()

    out = pd.DataFrame({
        "Año": s.index.to_numpy()[mask],
        "Partición": s["split"].to_numpy()[mask],
        "Real": real[mask],
    })
    for m in config.MODELS:
        err = np.abs(s[config.PRED_COLS[m]].to_numpy() - real)
        out[config.MODEL_LABELS[m]] = err[mask]
    return out.reset_index(drop=True)


def local_summary(
    df: pd.DataFrame, geo: str, sex: str, age: str
) -> pd.DataFrame | None:
    """MAE local por modelo: global y restringido a la partición de test."""
    tbl = local_error_table(df, geo, sex, age)
    if tbl is None:
        return None
    is_test = tbl["Partición"] == "test"
    rows = []
    for m in config.MODELS:
        col = config.MODEL_LABELS[m]
        rows.append({
            "Modelo": col,
            "MAE local": tbl[col].mean(),
            "MAE local (test)": tbl.loc[is_test, col].mean() if is_test.any()
            else np.nan,
        })
    return pd.DataFrame(rows)
