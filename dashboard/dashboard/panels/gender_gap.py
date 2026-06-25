"""gender_gap.py — Panel de brecha de género (paso 3c).

Evolución 2016–2025 de la tasa de desempleo juvenil de Mujeres frente a Hombres
en la región y cohorte de edad seleccionadas, con el cálculo dinámico de la
brecha (F − M) y su signo resaltado:

* fila superior: líneas de tasa de Mujeres y Hombres;
* fila inferior: barras de la brecha (F − M) en puntos porcentuales, coloreadas
  según el signo (mujeres por encima vs hombres por encima) con referencia en 0.

El signo de la brecha es relevante para el TFM: el EDA detectó un patrón bimodal
(sur de Europa con brecha favorable a los hombres en tasa —mujeres con más
desempleo— frente a algunos países bálticos con el signo invertido).

La cohorte de sexo global de la barra lateral NO aplica aquí: este panel siempre
contrasta F vs M. Sí usa la cohorte de edad seleccionada.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config

F_COLOR = "#d6336c"        # Mujeres
M_COLOR = "#1098ad"        # Hombres
GAP_FEM_HIGHER = "#d6336c"  # F − M >= 0 (mujeres con mayor tasa)
GAP_MAL_HIGHER = "#1098ad"  # F − M < 0  (hombres con mayor tasa)


def _fm_pivot(df: pd.DataFrame, geo: str, age: str) -> pd.DataFrame:
    """Tabla año × {F, M} con las tasas, reindexada al rango completo."""
    sub = df[
        (df["geo"] == geo)
        & (df["age"] == age)
        & (df["sex"].astype(str).isin(["F", "M"]))
    ].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["sex"] = sub["sex"].astype(str)
    piv = sub.pivot_table(index="year", columns="sex", values="unemp_rate")
    full = pd.RangeIndex(config.YEAR_MIN, config.YEAR_MAX + 1, name="year")
    return piv.reindex(full)


def render_figure(df: pd.DataFrame, geo: str, age: str) -> go.Figure | None:
    """Figura de brecha de género. Devuelve None si no hay F y M comparables."""
    piv = _fm_pivot(df, geo, age)
    if piv.empty or "F" not in piv or "M" not in piv:
        return None
    fem, mal = piv["F"], piv["M"]
    if (fem.notna() & mal.notna()).sum() == 0:
        return None  # nunca coinciden F y M en el mismo año

    years = piv.index.to_numpy()
    gap = fem - mal

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.64, 0.36], vertical_spacing=0.09,
        subplot_titles=("Tasa por sexo (%)", "Brecha Mujeres − Hombres (pp)"),
    )

    # Fila 1: líneas Mujeres / Hombres
    fig.add_trace(go.Scatter(
        x=years, y=fem, name="Mujeres", mode="lines+markers",
        line=dict(color=F_COLOR, width=3), marker=dict(size=7),
        connectgaps=False,
        hovertemplate="Mujeres: %{y:.1f}%<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=years, y=mal, name="Hombres", mode="lines+markers",
        line=dict(color=M_COLOR, width=3), marker=dict(size=7),
        connectgaps=False,
        hovertemplate="Hombres: %{y:.1f}%<extra></extra>",
    ), row=1, col=1)

    # Fila 2: brecha (F − M), barras coloreadas por signo
    bar_colors = [
        GAP_FEM_HIGHER if (pd.notna(g) and g >= 0) else GAP_MAL_HIGHER
        for g in gap
    ]
    fig.add_trace(go.Bar(
        x=years, y=gap, marker_color=bar_colors, name="Brecha F − M",
        showlegend=False,
        hovertemplate="%{y:+.1f} pp<extra></extra>",
    ), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="#888", width=1), row=2, col=1)

    fig.update_xaxes(
        dtick=1, range=[config.YEAR_MIN - 0.5, config.YEAR_MAX + 0.5], row=2, col=1
    )
    fig.update_yaxes(title_text="%", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="pp", zeroline=False, row=2, col=1)
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.06, x=0),
        margin=dict(t=70, b=40, l=55, r=20),
        template="plotly_white",
        height=480,
        bargap=0.25,
    )
    return fig


def gap_summary(df: pd.DataFrame, geo: str, age: str) -> dict | None:
    """Brecha del último año con F y M disponibles, y su dirección."""
    piv = _fm_pivot(df, geo, age)
    if piv.empty or "F" not in piv or "M" not in piv:
        return None
    both = piv.dropna(subset=["F", "M"])
    if both.empty:
        return None
    year = int(both.index[-1])
    fem = float(both.loc[year, "F"])
    mal = float(both.loc[year, "M"])
    gap = fem - mal
    direction = (
        "Mujeres por encima" if gap > 0
        else "Hombres por encima" if gap < 0
        else "Sin brecha"
    )
    return {"year": year, "f": fem, "m": mal, "gap": gap, "direction": direction}
