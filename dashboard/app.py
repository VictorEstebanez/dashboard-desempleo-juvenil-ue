"""app.py — Dashboard interactivo de desempleo juvenil en la UE.

Dashboard "map-first" del TFM: un mapa coroplético de NUTS-2 como elemento
central de navegación y, en pestañas, los paneles de detalle (serie temporal,
brecha de género, comparación de modelos y contexto territorial por país).

Ejecución:
    streamlit run app.py

Requiere haber generado antes ``data/processed/`` con:
    python scripts/prepare_dashboard_data.py
"""
from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

import config
from dashboard import data_loader as dl
from dashboard import maps, state
from dashboard.panels import time_series
from dashboard.panels import gender_gap
from dashboard.panels import model_compare
from dashboard.panels import territorial

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Desempleo juvenil UE — NUTS-2",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
state.init_state()

# Estilos ligeros para un acabado más limpio (sin alterar el tema base).
_CSS = """
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 2rem; }
  div[data-testid="stMetricValue"] { font-size: 1.5rem; }
  .stTabs [data-baseweb="tab-list"] { gap: 4px; }
  .stTabs [data-baseweb="tab"] {
      padding: 8px 16px; font-weight: 600;
  }
  iframe[title="streamlit_folium.st_folium"] { border-radius: 8px; }
  section[data-testid="stSidebar"] { width: 340px !important; }
</style>
"""


def _on_region_change() -> None:
    """Callback del selector de región: escribe en la fuente de verdad."""
    choice = st.session_state.region_select
    state.set_region(None if choice == "__none__" else choice)


# ---------------------------------------------------------------------------
# Barra lateral: controles globales
# ---------------------------------------------------------------------------
def render_sidebar() -> None:
    """Controles de cohorte y año, y selectores de región y país."""
    with st.sidebar:
        st.header("Controles")

        st.markdown("**Cohorte**")
        st.selectbox(
            "Sexo", config.SEXES, key="sex",
            format_func=lambda s: config.SEX_LABELS[s],
        )
        st.selectbox(
            "Edad", config.AGES, key="age",
            format_func=lambda a: f"{config.AGE_LABELS[a]} años",
        )
        st.select_slider(
            "Año",
            options=list(range(config.YEAR_MIN, config.YEAR_MAX + 1)),
            key="year",
        )

        st.divider()
        st.markdown("**Selección**")

        # Selector de región (sincronizado con sel_geo antes de instanciarse,
        # para reflejar también los clics en el mapa).
        opts = dl.nuts2_options()
        codes = [c for c, _, _ in opts]
        labels = {c: f"{name} · {cc} ({c})" for c, name, cc in opts}
        st.session_state.region_select = st.session_state.sel_geo or "__none__"
        st.selectbox(
            "Región (NUTS-2)",
            options=["__none__"] + codes,
            key="region_select",
            on_change=_on_region_change,
            format_func=lambda c: ("— clic en el mapa o elige —"
                                   if c == "__none__" else labels[c]),
            help="También puedes hacer clic en una región del mapa.",
        )

        if st.session_state.sel_geo:
            if st.button("Limpiar selección", width="stretch"):
                state.set_region(None)
                st.rerun()

        st.divider()
        st.caption(
            "Datos: Eurostat `yth_empl_110` (2016–2025). Geometrías: GISCO "
            "NUTS 2024 (reproyectadas a WGS84). Predicciones de 4 modelos de "
            "aprendizaje automático con partición temporal estricta."
        )


# ---------------------------------------------------------------------------
# Mapa principal (con persistencia de vista)
# ---------------------------------------------------------------------------
def render_map(sex: str, age: str, year: int) -> None:
    """Dibuja el coroplético principal, conserva la vista y captura el clic."""
    geojson = dl.load_geojson()
    rate_by_code = dl.rates_for(sex, age, year)
    vmin, vmax = dl.color_domain()

    n_con_dato = sum(1 for v in rate_by_code.values() if v is not None)
    st.caption(
        f"**{config.SEX_LABELS[sex]} · {config.AGE_LABELS[age]} años · {year}** — "
        f"{n_con_dato} regiones con dato · escala de color fija y comparable "
        "entre años · clic en una región para seleccionarla"
    )

    fmap = maps.build_choropleth(
        geojson, rate_by_code, vmin, vmax,
        selected=st.session_state.sel_geo,
        center=st.session_state.get("map_center"),
        zoom=st.session_state.get("map_zoom"),
    )
    map_state = st_folium(
        fmap,
        key="main_map",
        use_container_width=True,
        height=560,
        returned_objects=["last_active_drawing", "center", "zoom"],
    )

    # Conserva la vista (centro/zoom) para no reencuadrar en cada rerun.
    if map_state:
        if map_state.get("center"):
            st.session_state.map_center = map_state["center"]
        if map_state.get("zoom") is not None:
            st.session_state.map_zoom = map_state["zoom"]

    # Captura del clic -> selecciona la región.
    clicked = (map_state or {}).get("last_active_drawing")
    if clicked:
        code = (clicked.get("properties") or {}).get("NUTS_ID")
        if code and code != st.session_state.sel_geo:
            state.set_region(code)
            st.rerun()


# ---------------------------------------------------------------------------
# Banner de selección (resumen compacto sobre las pestañas)
# ---------------------------------------------------------------------------
def render_selection_banner(sex: str, age: str, year: int) -> None:
    """Tira compacta con la región seleccionada y su país."""
    sel = st.session_state.sel_geo
    names = dl.geo_names()
    countries = dl.geo_country_names()

    c1, c2, c3 = st.columns([2, 2, 3])

    with c1:
        if sel:
            df = dl.load_dashboard_df()
            row = df[
                (df["geo"] == sel) & (df["sex"] == sex)
                & (df["age"] == age) & (df["year"] == year)
            ]
            rate = float(row["unemp_rate"].iloc[0]) if not row.empty else None
            eu = dl.load_eu_reference()
            er = eu[(eu["sex"] == sex) & (eu["age"] == age) & (eu["year"] == year)]
            delta = None
            if rate is not None and not er.empty:
                delta = f"{rate - float(er['eu27_mean'].iloc[0]):+.1f} pp vs UE-27"
            st.metric(
                f"Región · {names.get(sel, sel)}",
                f"{rate:.1f} %" if rate is not None else "Sin datos",
                delta=delta, delta_color="inverse",
            )
        else:
            st.metric("Región", "—")

    with c2:
        if sel:
            st.metric("País", countries.get(sel, "—"))
        else:
            st.metric("País", "—")

    with c3:
        st.caption(
            "Selecciona una **región** (clic en el mapa o desplegable de la "
            "barra lateral) para ver sus pestañas de detalle y el contexto "
            "territorial de su país. Cohorte y año se controlan en la barra "
            "lateral."
        )


# ---------------------------------------------------------------------------
# Panel de serie temporal (paso 3b)
# ---------------------------------------------------------------------------
def render_time_series_section(sex: str, age: str) -> None:
    """Evolución temporal de la región seleccionada con predicción RF y UE-27."""
    sel = st.session_state.sel_geo
    if not sel:
        st.info(
            "Selecciona una región (mapa o selector) para ver su evolución "
            "2016–2025."
        )
        return

    df = dl.load_dashboard_df()
    eu_ref = dl.load_eu_reference()

    # Controles locales del panel.
    c1, c2, c3, _ = st.columns([1.1, 1.4, 1.1, 2.4])
    show_pred = c1.checkbox("Predicción RF", value=True, key="ts_pred")
    show_bands = c2.checkbox("Bandas train/val/test", value=True, key="ts_bands")
    show_eu = c3.checkbox("Media UE-27", value=True, key="ts_eu")

    fig = time_series.render_figure(
        df, eu_ref, sel, sex, age,
        show_pred=show_pred, show_bands=show_bands, show_eu=show_eu,
    )
    if fig is None:
        st.warning(
            "Esta región no tiene serie temporal para la cohorte seleccionada. "
            "Prueba otra combinación de sexo/edad."
        )
        return

    # Métrica de contexto: último dato real vs media UE-27 de ese año.
    summ = time_series.context_summary(df, eu_ref, sel, sex, age)
    if summ:
        m1, _m2 = st.columns([1, 4])
        with m1:
            delta = (
                f"{summ['delta_vs_eu']:+.1f} pp vs UE-27"
                if summ["delta_vs_eu"] is not None else None
            )
            st.metric(
                f"Último dato ({summ['year']})",
                f"{summ['rate']:.1f} %",
                delta=delta,
                delta_color="inverse",  # por encima de la UE = peor (rojo)
            )

    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Panel de brecha de género (paso 3c)
# ---------------------------------------------------------------------------
def render_gender_gap_section(age: str) -> None:
    """Mujeres vs Hombres y brecha F − M para la región y edad seleccionadas."""
    sel = st.session_state.sel_geo
    if not sel:
        st.info("Selecciona una región para comparar la tasa de mujeres y hombres.")
        return

    df = dl.load_dashboard_df()
    fig = gender_gap.render_figure(df, sel, age)
    if fig is None:
        st.warning(
            "Esta región no dispone de datos de Mujeres y Hombres comparables "
            f"para la cohorte {config.AGE_LABELS[age]} años."
        )
        return

    summ = gender_gap.gap_summary(df, sel, age)
    if summ:
        m1, _m2 = st.columns([1.3, 4])
        with m1:
            st.metric(
                f"Brecha último año ({summ['year']})",
                f"{summ['gap']:+.1f} pp",
                delta=summ["direction"],
                delta_color="off",  # ninguna dirección es 'buena' en sí
            )

    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Panel de comparación de modelos (paso 3d)
# ---------------------------------------------------------------------------
def render_model_compare_section(sex: str, age: str) -> None:
    """Predicciones de los 4 modelos vs real + error absoluto local por año."""
    sel = st.session_state.sel_geo
    if not sel:
        st.info("Selecciona una región para comparar los cuatro modelos.")
        return

    df = dl.load_dashboard_df()
    show_bands = st.checkbox(
        "Bandas train/val/test", value=True, key="mc_bands"
    )
    fig = model_compare.render_figure(df, sel, sex, age, show_bands=show_bands)
    if fig is None:
        st.warning(
            "Esta región no tiene serie para la cohorte seleccionada; no se "
            "pueden comparar los modelos."
        )
        return
    st.plotly_chart(fig, width="stretch")

    # Tabla de error absoluto local por año (mejor modelo resaltado por fila)
    tbl = model_compare.local_error_table(df, sel, sex, age)
    summ = model_compare.local_summary(df, sel, sex, age)
    model_cols = [config.MODEL_LABELS[m] for m in config.MODELS]

    c_tbl, c_sum = st.columns([3, 2], gap="medium")
    with c_tbl:
        st.markdown("**Error absoluto por año** (pp) · verde = mejor modelo del año")
        fmt = {"Real": "{:.1f}", **{c: "{:.2f}" for c in model_cols}}
        styler = (
            tbl.style.format(fmt)
            .highlight_min(subset=model_cols, axis=1, color="#c8f7c5")
        )
        st.dataframe(styler, hide_index=True, width="stretch")

    with c_sum:
        st.markdown("**MAE local** (pp) · verde = mejor")
        styler2 = (
            summ.style.format(
                {"MAE local": "{:.2f}", "MAE local (test)": "{:.2f}"}
            )
            .highlight_min(subset=["MAE local", "MAE local (test)"], color="#c8f7c5")
        )
        st.dataframe(styler2, hide_index=True, width="stretch")
        st.caption(
            "El mejor modelo *local* puede no ser el ganador global (RF): la "
            "comparación por serie revela la heterogeneidad regional."
        )

    with st.expander("Métricas globales del estudio (todas las series · test)"):
        cmp = dl.load_model_comparison()
        r2_col = "R²" if "R²" in cmp.columns else (
            "R2" if "R2" in cmp.columns else cmp.columns[-2]
        )
        cols = [c for c in ["model", "n", "MAE", "RMSE", r2_col, "bias"]
                if c in cmp.columns]
        gtest = cmp[cmp["split"] == "test"][cols].copy()
        gtest["model"] = gtest["model"].map(
            lambda m: config.MODEL_LABELS.get(m, m)
        )
        st.dataframe(gtest, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Panel de contexto territorial — país (paso 3e)
# ---------------------------------------------------------------------------
def render_territorial_section(sex: str, age: str, year: int) -> None:
    """Ranking de NUTS-2, mini-mapa y dispersión del país de la región elegida.

    El país se deriva de la región seleccionada: no hay selección de país
    independiente.
    """
    sel = st.session_state.sel_geo
    country = dl.geo_country_code_map().get(sel) if sel else None

    if not country:
        st.info(
            "Selecciona una región (clic en el mapa o desplegable) para ver el "
            "contexto territorial de su país: ranking de regiones NUTS-2, "
            "mini-mapa y dispersión intra-país."
        )
        return

    df = dl.load_dashboard_df()
    cstats = dl.load_country_stats()
    geojson = dl.load_geojson()
    vmin, vmax = dl.color_domain()
    cname = dl.country_name_map().get(country, country)

    st.markdown(
        f"**{cname}** · {config.SEX_LABELS[sex]} · "
        f"{config.AGE_LABELS[age]} años · {year}"
    )

    col_rank, col_map = st.columns([1, 1], gap="medium")

    with col_rank:
        st.markdown("**Ranking de regiones NUTS-2**")
        tbl, national = territorial.ranking_table(df, country, sex, age, year)
        if tbl is None:
            st.warning("Sin datos de regiones para esta cohorte/año.")
        else:
            st.dataframe(
                tbl, hide_index=True, width="stretch",
                column_config={
                    "Tasa (%)": st.column_config.ProgressColumn(
                        "Tasa (%)", format="%.1f",
                        min_value=0.0, max_value=float(vmax),
                    ),
                },
            )
            if national is not None:
                st.caption(
                    f"Tasa nacional (ponderada por población): {national:.1f} %"
                )

    with col_map:
        st.markdown("**Mini-mapa**")
        mfig = territorial.build_minimap(
            geojson, df, country, sex, age, year, vmin, vmax
        )
        if mfig is None:
            st.warning("Sin geometrías/datos para representar el mini-mapa.")
        else:
            st.plotly_chart(mfig, width="stretch")

    st.markdown("**Dispersión intra-país en el tiempo**")
    dfig = territorial.dispersion_figure(cstats, country, sex, age)
    if dfig is None:
        st.warning("Sin datos de dispersión para esta cohorte.")
    else:
        st.plotly_chart(dfig, width="stretch")
        st.caption(
            "La banda recoge el rango regional (min–max). La media regional es "
            "no ponderada; la tasa nacional pondera por población, de ahí que "
            "no coincidan."
        )


# ---------------------------------------------------------------------------
# Cuerpo principal
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    st.title("Desempleo juvenil en la Unión Europea")
    st.caption(
        "Estimación mediante aprendizaje automático y datos abiertos de "
        "Eurostat · Nivel regional NUTS-2 · TFM Máster en IA (UNIR)"
    )

    render_sidebar()
    sex = st.session_state.sex
    age = st.session_state.age
    year = st.session_state.year

    # Mapa principal (elemento central del paradigma map-first)
    render_map(sex, age, year)

    # Resumen compacto de la selección
    render_selection_banner(sex, age, year)

    st.divider()

    # Paneles de detalle organizados en pestañas
    tab_ts, tab_gg, tab_mc, tab_terr = st.tabs([
        "Serie temporal",
        "Brecha de género",
        "Comparación de modelos",
        "Contexto territorial",
    ])
    with tab_ts:
        render_time_series_section(sex, age)
    with tab_gg:
        render_gender_gap_section(age)
    with tab_mc:
        render_model_compare_section(sex, age)
    with tab_terr:
        render_territorial_section(sex, age, year)


if __name__ == "__main__":
    main()
