"""config.py — Configuración central del dashboard de desempleo juvenil UE.

Punto único de definición de rutas, constantes, valores por defecto y
parámetros de presentación. Lo importan tanto el script de preparación de
datos (``scripts/prepare_dashboard_data.py``) como la aplicación en
ejecución (``app.py`` y los módulos de ``dashboard/``), de modo que
cualquier cambio se realiza en un solo lugar.

TFM — "Análisis y estimación del desempleo juvenil en la Unión Europea
mediante técnicas de aprendizaje automático y datos abiertos de Eurostat".
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas del proyecto
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
ASSETS_DIR: Path = ROOT_DIR / "assets"

# Insumos sin procesar (raw)
RAW_PARQUET: Path = RAW_DIR / "dashboard_data.parquet"
RAW_GEOJSON: Path = RAW_DIR / "NUTS_RG_20M_2024_3035.geojson"
RAW_COMPARISON: Path = RAW_DIR / "comparison_all_models.csv"
RAW_IMPORTANCE: Path = RAW_DIR / "rf_permutation_importance.csv"

# Artefactos generados por el script de preparación (processed)
PROC_PARQUET: Path = PROCESSED_DIR / "dashboard.parquet"
PROC_GEOJSON: Path = PROCESSED_DIR / "nuts2.geojson"
PROC_EU_REF: Path = PROCESSED_DIR / "eu_reference.parquet"
PROC_COUNTRY_STATS: Path = PROCESSED_DIR / "country_stats.parquet"
PROC_MANIFEST: Path = PROCESSED_DIR / "manifest.json"

# ---------------------------------------------------------------------------
# Sistemas de referencia de coordenadas (CRS)
# ---------------------------------------------------------------------------
# El GeoJSON de GISCO viene en LAEA Europa (metros). Leaflet/Folium exige
# WGS84 (grados), así que el script de preparación reproyecta 3035 -> 4326.
CRS_SOURCE: str = "EPSG:3035"
CRS_TARGET: str = "EPSG:4326"

# URL de respaldo (GISCO) por si el GeoJSON no está en data/raw/.
GISCO_GEOJSON_URL: str = (
    "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/"
    "NUTS_RG_20M_2024_3035.geojson"
)

# ---------------------------------------------------------------------------
# Conjunto EU-27
# ---------------------------------------------------------------------------
# Estados miembro de la UE (códigos Eurostat; 'EL' = Grecia, 'UK' no aplica).
# Validado contra el flag EU_STAT == 'T' del propio GeoJSON de GISCO.
# Se usa para acotar la "media UE" de referencia y excluir países AELC
# (CH, IS, NO) y candidatos (TR, RS, MK) presentes en los datos.
EU27: frozenset[str] = frozenset({
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR",
    "HR", "HU", "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO",
    "SE", "SI", "SK",
})

# Nombres de país en español (códigos Eurostat). Los nombres de región se
# mantienen en su forma local del GeoJSON (las NUTS-2 españolas ya están en
# español; para las extranjeras no existe un exónimo español estándar).
COUNTRY_NAMES_ES: dict[str, str] = {
    "AT": "Austria", "BE": "Bélgica", "BG": "Bulgaria", "CY": "Chipre",
    "CZ": "Chequia", "DE": "Alemania", "DK": "Dinamarca", "EE": "Estonia",
    "EL": "Grecia", "ES": "España", "FI": "Finlandia", "FR": "Francia",
    "HR": "Croacia", "HU": "Hungría", "IE": "Irlanda", "IT": "Italia",
    "LT": "Lituania", "LU": "Luxemburgo", "LV": "Letonia", "MT": "Malta",
    "NL": "Países Bajos", "PL": "Polonia", "PT": "Portugal", "RO": "Rumanía",
    "SE": "Suecia", "SI": "Eslovenia", "SK": "Eslovaquia",
    "CH": "Suiza", "IS": "Islandia", "NO": "Noruega", "TR": "Turquía",
    "RS": "Serbia", "MK": "Macedonia del Norte",
}

# ---------------------------------------------------------------------------
# Particiones temporales del modelo
# ---------------------------------------------------------------------------
YEAR_MIN: int = 2016
YEAR_MAX: int = 2025
TRAIN_END: int = 2022   # train: año <= 2022
VAL_YEAR: int = 2023    # val:   año == 2023
TEST_START: int = 2024  # test:  año >= 2024

# Rangos (inclusivos) para el sombreado train/val/test en los gráficos.
SPLIT_BANDS: dict[str, tuple[int, int]] = {
    "train": (2016, 2022),
    "val": (2023, 2023),
    "test": (2024, 2025),
}
SPLIT_LABELS: dict[str, str] = {
    "train": "Entrenamiento", "val": "Validación", "test": "Test",
}
SPLIT_COLORS: dict[str, str] = {
    "train": "rgba(99,110,250,0.08)",
    "val": "rgba(239,85,59,0.08)",
    "test": "rgba(0,204,150,0.10)",
}

# ---------------------------------------------------------------------------
# Cohortes (sexo y edad)
# ---------------------------------------------------------------------------
SEXES: list[str] = ["T", "F", "M"]
SEX_LABELS: dict[str, str] = {"T": "Total", "F": "Mujeres", "M": "Hombres"}

AGES: list[str] = ["Y15-19", "Y15-24", "Y15-29", "Y20-24", "Y20-29", "Y25-29"]
AGE_LABELS: dict[str, str] = {
    "Y15-19": "15–19", "Y15-24": "15–24", "Y15-29": "15–29",
    "Y20-24": "20–24", "Y20-29": "20–29", "Y25-29": "25–29",
}
# Cohortes desagregadas (no solapadas) -> panel de comparación por edad.
AGES_DISAGG: list[str] = ["Y15-19", "Y20-24", "Y25-29"]
# Cohortes agregadas (is_aggregate_age == 1).
AGES_AGG: list[str] = ["Y15-24", "Y15-29", "Y20-29"]

# ---------------------------------------------------------------------------
# Valores por defecto de la interfaz
# ---------------------------------------------------------------------------
DEFAULT_SEX: str = "T"          # Total
DEFAULT_AGE: str = "Y15-24"     # 15–24 (cohorte de referencia clásica)
DEFAULT_YEAR: int = YEAR_MAX    # 2025

# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
MODELS: list[str] = ["naive", "ridge", "rf", "mlp"]
MODEL_LABELS: dict[str, str] = {
    "naive": "Naïve (media regional)",
    "ridge": "Ridge",
    "rf": "Random Forest",
    "mlp": "MLP",
}
MODEL_COLORS: dict[str, str] = {
    "naive": "#9e9e9e", "ridge": "#636efa", "rf": "#00a86b", "mlp": "#ab63fa",
}
PRED_COLS: dict[str, str] = {m: f"pred_{m}" for m in MODELS}
BEST_MODEL: str = "rf"

# ---------------------------------------------------------------------------
# Presentación del mapa
# ---------------------------------------------------------------------------
# Vista fija sobre la Europa continental: evita que las regiones
# ultraperiféricas (Canarias, Azores, Madeira, DOM franceses) expandan el
# encuadre y dejen el mapa inservible tras la reproyección.
MAP_CENTER: tuple[float, float] = (54.0, 12.0)
MAP_ZOOM: int = 4
MAP_BOUNDS: list[list[float]] = [[34.0, -25.0], [72.0, 45.0]]  # [[lat,lon] SW, [lat,lon] NE]

CHOROPLETH_PALETTE: str = "YlOrRd"   # secuencial; tasas más altas = más intenso
NODATA_COLOR: str = "#d9d9d9"        # regiones sin dato en la cohorte/año

# ---------------------------------------------------------------------------
# Simplificación de geometría (solo en tiempo de preparación)
# ---------------------------------------------------------------------------
# Tolerancia en grados para shapely.simplify(preserve_topology=True).
# 0.0 desactiva la simplificación. A resolución 20M (ya gruesa) un valor
# pequeño basta para aligerar el GeoJSON sin degradación visual perceptible
# al nivel de zoom continental. Nota: la simplificación es por polígono, por
# lo que puede introducir microdiscrepancias en fronteras compartidas, no
# perceptibles a esta escala.
GEOM_SIMPLIFY_TOLERANCE: float = 0.01
GEOM_COORD_PRECISION: int = 5   # decimales al redondear coordenadas (~1 m)
