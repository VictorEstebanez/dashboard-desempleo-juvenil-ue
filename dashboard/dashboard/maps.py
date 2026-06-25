"""maps.py — Construcción del mapa coroplético principal (Folium).

Genera un mapa de NUTS-2 coloreado por la tasa de desempleo de la cohorte y el
año seleccionados. Cada región es clicable; ``app.py`` captura el clic mediante
``st_folium`` y actualiza la selección.

Notas de diseño
---------------
* La vista se fija a la Europa continental (``config.MAP_BOUNDS``) para que las
  regiones ultraperiféricas (Canarias, Azores, Madeira, DOM franceses) no
  expandan el encuadre tras la reproyección.
* La escala de color es FIJA (ver ``data_loader.color_domain``) para que la
  animación por años sea comparable.
* Las regiones sin dato para la cohorte/año se pintan en gris (``NODATA_COLOR``).
* No se muta el GeoJSON cacheado: se construyen propiedades nuevas reutilizando
  las geometrías por referencia.
"""
from __future__ import annotations

import branca.colormap as cm
import folium

import config


def _fmt_rate(rate: float | None) -> str:
    """Etiqueta legible de la tasa para el tooltip."""
    return "Sin datos" if rate is None else f"{rate:.1f} %"


def make_colormap(vmin: float, vmax: float) -> cm.LinearColormap:
    """Escala de color secuencial (YlOrRd) sobre el dominio dado."""
    colormap = cm.linear.YlOrRd_09.scale(vmin, vmax)
    colormap.caption = "Tasa de desempleo juvenil (%)"
    return colormap


def build_choropleth(
    base_geojson: dict,
    rate_by_code: dict[str, float],
    vmin: float,
    vmax: float,
    selected: str | None = None,
    center: dict | None = None,
    zoom: float | None = None,
) -> folium.Map:
    """Devuelve un ``folium.Map`` coroplético para la cohorte/año actuales.

    Parameters
    ----------
    base_geojson : GeoJSON de NUTS-2 (EPSG:4326) cargado por ``data_loader``.
    rate_by_code : {NUTS_ID: tasa} de la cohorte/año seleccionados.
    vmin, vmax   : dominio fijo de la escala de color.
    selected     : NUTS_ID de la región a resaltar, si la hay.
    center, zoom : vista a restaurar (lat/lng y nivel de zoom). Si se aportan,
                   se respeta la posición del usuario en lugar de reencuadrar.
    """
    colormap = make_colormap(vmin, vmax)

    # Inyecta tasa y etiqueta por región SIN mutar el GeoJSON cacheado
    # (se reutilizan las geometrías por referencia).
    features = []
    for feat in base_geojson["features"]:
        code = feat["properties"]["NUTS_ID"]
        rate = rate_by_code.get(code)
        props = {
            **feat["properties"],
            "rate": rate,
            "rate_label": _fmt_rate(rate),
        }
        features.append(
            {"type": "Feature", "properties": props, "geometry": feat["geometry"]}
        )
    fc = {"type": "FeatureCollection", "features": features}

    use_saved = center is not None and zoom is not None
    m = folium.Map(
        location=[center["lat"], center["lng"]] if use_saved else config.MAP_CENTER,
        zoom_start=zoom if use_saved else config.MAP_ZOOM,
        tiles="cartodbpositron",
        control_scale=True,
        max_bounds=True,
        min_zoom=3,
    )
    if not use_saved:
        m.fit_bounds(config.MAP_BOUNDS)

    def style_function(feature: dict) -> dict:
        rate = feature["properties"]["rate"]
        is_sel = feature["properties"]["NUTS_ID"] == selected
        if rate is None:
            fill = config.NODATA_COLOR
            opacity = 0.45
        else:
            fill = colormap(min(max(rate, vmin), vmax))
            opacity = 0.85
        return {
            "fillColor": fill,
            "color": "#222222" if is_sel else "#ffffff",
            "weight": 3.0 if is_sel else 0.5,
            "fillOpacity": 0.95 if is_sel else opacity,
        }

    def highlight_function(_feature: dict) -> dict:
        return {"weight": 3.0, "color": "#000000", "fillOpacity": 0.92}

    tooltip = folium.GeoJsonTooltip(
        fields=["NAME", "rate_label", "CNTR_CODE"],
        aliases=["Región:", "Tasa:", "País:"],
        sticky=True,
        labels=True,
    )

    folium.GeoJson(
        fc,
        name="NUTS-2",
        style_function=style_function,
        highlight_function=highlight_function,
        tooltip=tooltip,
        smooth_factor=0.5,
    ).add_to(m)

    colormap.add_to(m)
    return m
