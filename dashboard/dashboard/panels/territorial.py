"""territorial.py — Panel de contexto territorial por país (paso 3e).

Al seleccionar un país en la barra lateral se muestra:

* el **ranking** de sus regiones NUTS-2 por tasa de desempleo (cohorte/año
  activos), ordenable;
* un **mini-mapa** coroplético de esas regiones (Plotly, acotado al país);
* la **dispersión intra-país** a lo largo del tiempo: banda min–max de las
  regiones, media regional (no ponderada) y tasa nacional (ponderada por
  población), a partir de ``country_stats.parquet`` precomputado.

El contraste media regional vs tasa nacional ilustra el efecto de ponderación
poblacional documentado en el ETL (Total ≠ promedio simple de regiones).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import config


def ranking_table(
    df: pd.DataFrame, country: str, sex: str, age: str, year: int
) -> tuple[pd.DataFrame | None, float | None]:
    """Ranking de NUTS-2 del país por tasa (desc.) y la tasa nacional."""
    sub = df[
        (df["geo_level"] == "nuts2")
        & (df["country_code"] == country)
        & (df["sex"] == sex)
        & (df["age"] == age)
        & (df["year"] == year)
    ]
    if sub.empty:
        return None, None
    out = (
        sub[["geo_name", "geo", "unemp_rate"]]
        .rename(columns={
            "geo_name": "Región", "geo": "Código", "unemp_rate": "Tasa (%)",
        })
        .sort_values("Tasa (%)", ascending=False)
        .reset_index(drop=True)
    )
    out.insert(0, "#", range(1, len(out) + 1))

    nat = df[
        (df["geo_level"] == "country")
        & (df["country_code"] == country)
        & (df["sex"] == sex)
        & (df["age"] == age)
        & (df["year"] == year)
    ]
    national = float(nat["unemp_rate"].iloc[0]) if not nat.empty else None
    return out, national


def _centroid_points(features: list[dict]) -> list[tuple[float, float]]:
    """Centroide aproximado (media de vértices) de cada feature."""
    pts = []
    for f in features:
        lons: list[float] = []
        lats: list[float] = []
        stack = [f["geometry"]["coordinates"]]
        while stack:
            c = stack.pop()
            if isinstance(c[0], (int, float)):
                lons.append(c[0])
                lats.append(c[1])
            else:
                stack.extend(c)
        if lons:
            pts.append((sum(lons) / len(lons), sum(lats) / len(lats)))
    return pts


def _map_view(features: list[dict]) -> tuple[dict, float]:
    """Centro y zoom del mini-mapa a partir de los centroides de región.

    Usa la mediana como centro y la **desviación absoluta mediana (MAD)** como
    medida de dispersión para el zoom. La MAD es muy robusta a valores extremos,
    de modo que regiones ultraperiféricas (Canarias, DOM franceses…) apenas
    afectan al encuadre del territorio principal —siguen dibujándose, solo
    quedan fuera del centro—.
    """
    pts = _centroid_points(features)
    if not pts:
        return {"lat": 50.0, "lon": 10.0}, 3.5
    lons = np.array([p[0] for p in pts])
    lats = np.array([p[1] for p in pts])
    clon, clat = float(np.median(lons)), float(np.median(lats))
    mad = max(
        float(np.median(np.abs(lons - clon))),
        float(np.median(np.abs(lats - clat))),
        0.3,  # cota inferior: evita zoom excesivo en países de 1–2 regiones
    )
    span = mad * 4.0  # encuadra aproximadamente ±2 MAD
    zoom = float(np.clip(np.log2(360.0 / span) - 1.8, 2.5, 7.5))
    return {"lon": clon, "lat": clat}, zoom


def build_minimap(
    geojson: dict,
    df: pd.DataFrame,
    country: str,
    sex: str,
    age: str,
    year: int,
    vmin: float,
    vmax: float,
) -> go.Figure | None:
    """Mini-mapa coroplético de las NUTS-2 del país (maplibre, fondo blanco).

    Usa ``map_style='white-bg'``: totalmente autónomo (sin descargas externas),
    lo que evita la dependencia del topojson base de Plotly. El contexto
    geográfico con basemap ya lo aporta el mapa principal.
    """
    feats = [
        f for f in geojson["features"]
        if f["properties"].get("CNTR_CODE") == country
    ]
    if not feats:
        return None

    sub = df[
        (df["geo_level"] == "nuts2")
        & (df["country_code"] == country)
        & (df["sex"] == sex)
        & (df["age"] == age)
        & (df["year"] == year)
    ]
    rates = dict(zip(sub["geo"].astype(str), sub["unemp_rate"].astype(float)))

    codes = [f["properties"]["NUTS_ID"] for f in feats]
    names = [f["properties"].get("NAME", c) for f, c in zip(feats, codes)]
    z = [rates.get(c) for c in codes]
    if all(v is None for v in z):
        return None

    center, zoom = _map_view(feats)

    fig = go.Figure(go.Choroplethmap(
        geojson={"type": "FeatureCollection", "features": feats},
        locations=codes,
        z=z,
        featureidkey="properties.NUTS_ID",
        colorscale=config.CHOROPLETH_PALETTE,
        zmin=vmin, zmax=vmax,
        marker_line_color="white", marker_line_width=0.5,
        colorbar=dict(title="%", thickness=12),
        text=names,
        hovertemplate="%{text}<br>%{z:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        map_style="white-bg",
        map_center=center,
        map_zoom=zoom,
        margin=dict(t=10, b=10, l=0, r=0),
        height=380,
    )
    return fig


def dispersion_figure(
    country_stats: pd.DataFrame, country: str, sex: str, age: str
) -> go.Figure | None:
    """Evolución de la dispersión intra-país: banda min–max, media y nacional."""
    sub = (
        country_stats[
            (country_stats["country_code"] == country)
            & (country_stats["sex"] == sex)
            & (country_stats["age"] == age)
        ]
        .sort_values("year")
    )
    if sub.empty or sub["n2_mean"].notna().sum() == 0:
        return None

    years = sub["year"].to_numpy()
    fig = go.Figure()

    # Banda min–max (rango regional)
    fig.add_trace(go.Scatter(
        x=years, y=sub["n2_max"], mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=sub["n2_min"], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(253,141,60,0.18)",
        name="Rango regional (min–max)", hoverinfo="skip",
    ))

    # Media regional (no ponderada)
    fig.add_trace(go.Scatter(
        x=years, y=sub["n2_mean"], mode="lines+markers",
        name="Media regional (no ponderada)",
        line=dict(color="#e8590c", width=2.5),
        hovertemplate="Media: %{y:.1f}%<extra></extra>",
    ))

    # Tasa nacional (ponderada por población)
    if sub["national_rate"].notna().any():
        fig.add_trace(go.Scatter(
            x=years, y=sub["national_rate"], mode="lines+markers",
            name="Tasa nacional (ponderada)",
            line=dict(color="#1f77b4", width=2, dash="dash"),
            hovertemplate="Nacional: %{y:.1f}%<extra></extra>",
        ))

    fig.update_layout(
        xaxis=dict(
            title="Año", dtick=1,
            range=[config.YEAR_MIN - 0.5, config.YEAR_MAX + 0.5],
        ),
        yaxis=dict(title="Tasa de desempleo (%)", rangemode="tozero"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0),
        margin=dict(t=20, b=40, l=60, r=20),
        template="plotly_white",
        height=400,
    )
    return fig
