"""time_series.py — Panel de serie temporal (paso 3b).

Evolución 2016–2025 de la tasa de desempleo juvenil de la región seleccionada
para la cohorte activa (sexo × edad), con:

* la serie real,
* la predicción del modelo Random Forest superpuesta,
* el sombreado de las particiones train/val/test,
* la línea de referencia de la media UE-27.

La función ``render_figure`` devuelve una figura Plotly (o ``None`` si la región
no tiene datos para la cohorte). El control de cohorte/año vive en la barra
lateral global de ``app.py`` (paradigma map-first), por lo que el panel no
duplica esos selectores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config
from dashboard.panels._common import add_split_bands


def _region_series(df: pd.DataFrame, geo: str, sex: str, age: str) -> pd.DataFrame:
    """Serie de la región reindexada al rango completo de años (huecos = NaN).

    Reindexar fuerza que los años sin observación se dibujen como
    discontinuidades en lugar de unir puntos no contiguos con una recta.
    """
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
    df: pd.DataFrame,
    eu_ref: pd.DataFrame,
    geo: str,
    sex: str,
    age: str,
    *,
    show_pred: bool = True,
    show_bands: bool = True,
    show_eu: bool = True,
) -> go.Figure | None:
    """Construye la figura de serie temporal. Devuelve None si no hay datos."""
    s = _region_series(df, geo, sex, age)
    if s.empty or s["unemp_rate"].notna().sum() == 0:
        return None

    geo_name = (
        s["geo_name"].dropna().iloc[0] if s["geo_name"].notna().any() else geo
    )
    years = s.index.to_numpy()

    fig = go.Figure()

    if show_bands:
        add_split_bands(fig)

    # Referencia UE-27 (promedio no ponderado de las 27 tasas nacionales).
    if show_eu:
        ref = (
            eu_ref[(eu_ref["sex"] == sex) & (eu_ref["age"] == age)]
            .sort_values("year")
        )
        if not ref.empty:
            fig.add_trace(go.Scatter(
                x=ref["year"], y=ref["eu27_mean"],
                name="Media UE-27", mode="lines",
                line=dict(color="#9467bd", width=1.8, dash="dot"),
                hovertemplate="UE-27: %{y:.1f}%<extra></extra>",
            ))

    # Serie real
    fig.add_trace(go.Scatter(
        x=years, y=s["unemp_rate"],
        name="Tasa real", mode="lines+markers",
        line=dict(color="#1f77b4", width=3),
        marker=dict(size=7), connectgaps=False,
        hovertemplate="Real: %{y:.1f}%<extra></extra>",
    ))

    # Predicción Random Forest
    if show_pred:
        fig.add_trace(go.Scatter(
            x=years, y=s["pred_rf"],
            name="Predicción RF", mode="lines+markers",
            line=dict(color=config.MODEL_COLORS["rf"], width=2.5, dash="dash"),
            marker=dict(size=6, symbol="diamond"), connectgaps=False,
            hovertemplate="RF: %{y:.1f}%<extra></extra>",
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
        yaxis=dict(title="Tasa de desempleo (%)", rangemode="tozero", ticksuffix=""),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, x=0),
        margin=dict(t=60, b=40, l=60, r=20),
        template="plotly_white",
        height=420,
    )
    return fig


def context_summary(
    df: pd.DataFrame, eu_ref: pd.DataFrame, geo: str, sex: str, age: str
) -> dict | None:
    """Resumen para una métrica: último valor real y desviación vs UE-27.

    Usa el último año con dato real de la región y compara con la media UE-27
    de ese mismo año.
    """
    s = df[(df["geo"] == geo) & (df["sex"] == sex) & (df["age"] == age)]
    s = s[s["unemp_rate"].notna()].sort_values("year")
    if s.empty:
        return None
    last = s.iloc[-1]
    year = int(last["year"])
    ref = eu_ref[
        (eu_ref["sex"] == sex) & (eu_ref["age"] == age) & (eu_ref["year"] == year)
    ]
    eu_val = float(ref["eu27_mean"].iloc[0]) if not ref.empty else np.nan
    rate = float(last["unemp_rate"])
    return {
        "year": year,
        "rate": rate,
        "eu27": eu_val,
        "delta_vs_eu": (rate - eu_val) if not np.isnan(eu_val) else None,
    }
