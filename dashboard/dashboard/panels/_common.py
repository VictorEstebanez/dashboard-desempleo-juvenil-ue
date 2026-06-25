"""_common.py — Utilidades compartidas por los paneles.

Centraliza elementos reutilizables (de momento, el sombreado de las particiones
train/val/test) para evitar duplicación entre paneles.
"""
from __future__ import annotations

import plotly.graph_objects as go

import config


def add_split_bands(
    fig: go.Figure,
    *,
    row: int | None = None,
    col: int | None = None,
    label: bool = True,
) -> None:
    """Sombrea las bandas train/val/test y, opcionalmente, las rotula arriba.

    Si se indican ``row``/``col`` se aplica al subplot correspondiente (para
    figuras con ``make_subplots``); en una figura simple se omiten.
    """
    rc = dict(row=row, col=col) if row is not None else {}
    for split, (y0, y1) in config.SPLIT_BANDS.items():
        fig.add_vrect(
            x0=y0 - 0.5, x1=y1 + 0.5,
            fillcolor=config.SPLIT_COLORS[split],
            line_width=0, layer="below", **rc,
        )
    if label:
        for split, (y0, y1) in config.SPLIT_BANDS.items():
            fig.add_annotation(
                x=(y0 + y1) / 2, y=1.02, xref="x", yref="paper",
                text=config.SPLIT_LABELS[split], showarrow=False,
                font=dict(size=10, color="#777"), yanchor="bottom",
            )
