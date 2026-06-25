"""state.py — Gestión de la selección del usuario vía ``st.session_state``.

Centraliza las claves de estado para que la selección (región, cohorte, año)
persista entre reruns y sea coherente entre las dos vías de selección: clic en
el mapa y selectores de la barra lateral.

Claves
------
sex, age, year : controles globales de cohorte y año (ligados a widgets).
sel_geo        : código NUTS-2 seleccionado (o ``None``). Se gestiona de forma
                 manual —no ligado a un widget por ``key``— para poder
                 actualizarlo desde el clic del mapa sin chocar con la
                 instanciación del selector.
"""
from __future__ import annotations

import streamlit as st

import config


def init_state() -> None:
    """Inicializa las claves de estado con sus valores por defecto."""
    st.session_state.setdefault("sex", config.DEFAULT_SEX)
    st.session_state.setdefault("age", config.DEFAULT_AGE)
    st.session_state.setdefault("year", config.DEFAULT_YEAR)
    st.session_state.setdefault("sel_geo", None)


def set_region(code: str | None) -> None:
    """Fija la región NUTS-2 seleccionada."""
    st.session_state.sel_geo = code


def get_selection() -> dict:
    """Devuelve la selección actual como diccionario."""
    return {
        "sex": st.session_state.sex,
        "age": st.session_state.age,
        "year": st.session_state.year,
        "sel_geo": st.session_state.sel_geo,
    }
