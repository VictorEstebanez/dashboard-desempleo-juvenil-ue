# Dashboard interactivo de desempleo juvenil en la Unión Europea

Dashboard *map-first* desarrollado como parte del Capítulo 4 (Desarrollo de la
solución) del Trabajo Fin de Máster **«Análisis y estimación del desempleo
juvenil en la Unión Europea mediante técnicas de aprendizaje automático y datos
abiertos de Eurostat»** (Máster Universitario en Inteligencia Artificial, UNIR).

Un mapa coroplético de regiones NUTS-2 actúa como elemento central de
navegación; al seleccionar una región (clic en el mapa o desplegable) se
despliegan, en pestañas, paneles de detalle con la serie temporal, la brecha de
género, la comparación de los cuatro modelos y el contexto territorial por país.

---

## Requisitos

- **Python 3.12**
- Las dependencias de `requirements.txt` (se recomienda entorno virtual).
- Conexión a internet en el navegador para las teselas del mapa principal (el
  resto de componentes funciona sin conexión).

## Instalación

```bash
python -m venv .venv             # Windows: py -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
```

## Datos de entrada

Los insumos se ubican en `data/raw/`:

| Archivo | Descripción |
|---|---|
| `dashboard_data.parquet` | Datos reales + predicciones de los 4 modelos (48 938 filas). |
| `NUTS_RG_20M_2024_3035.geojson` | Geometrías NUTS 2024 de GISCO (EPSG:3035). |
| `comparison_all_models.csv` | Métricas globales de los modelos. |
| `rf_permutation_importance.csv` | Importancia de variables del Random Forest. |

El GeoJSON procede de **GISCO** (Eurostat). Si faltara, se puede descargar de
`https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2024_3035.geojson`
o dejar que el script de preparación lo descargue automáticamente (`--download`).

## Preparación de datos (una sola vez)

Genera los artefactos optimizados en `data/processed/` (reproyecta el GeoJSON a
WGS84, precomputa la referencia UE-27 y los estadísticos por país, y escribe un
informe de reproducibilidad en `manifest.json`):

```bash
python scripts/prepare_dashboard_data.py
```

Opciones útiles: `--simplify 0` (desactiva la simplificación de geometría),
`--download` (fuerza la descarga del GeoJSON desde GISCO). Ver `--help`.

> Si el repositorio ya incluye `data/processed/`, este paso es opcional para una
> ejecución inmediata, pero conviene ejecutarlo para garantizar la
> reproducibilidad.

## Ejecución

```bash
streamlit run app.py        # Windows: py -3 -m streamlit run app.py
```

La aplicación se abre en el navegador (por defecto `http://localhost:8501`).

---

## Uso

- **Barra lateral** — Cohorte (sexo y edad), año, y selectores de región
  (NUTS-2) y de país (contexto territorial). Un único botón limpia la selección.
- **Mapa principal** — Coroplético de NUTS-2 con escala de color fija (comparable
  entre años). Pasa el ratón para ver el detalle y haz clic para seleccionar una
  región. La vista (zoom/desplazamiento) se conserva al cambiar de año o cohorte.
- **Pestañas de detalle** (para la región seleccionada):
  - *Serie temporal*: evolución 2016–2025, predicción del Random Forest, bandas
    train/val/test y línea de referencia UE-27.
  - *Brecha de género*: tasa de Mujeres vs Hombres y brecha F − M con su signo.
  - *Comparación de modelos*: los 4 modelos frente al valor real y tabla de error
    absoluto local por año.
  - *Contexto territorial* (para el país seleccionado): ranking de regiones,
    mini-mapa y dispersión intra-país en el tiempo.

---

## Estructura del proyecto

```
.
├── app.py                       Aplicación Streamlit (orquestación + layout)
├── config.py                    Configuración central (rutas, constantes, EU-27)
├── requirements.txt             Dependencias con versiones fijadas
├── README.md
├── .streamlit/
│   └── config.toml              Tema visual
├── data/
│   ├── raw/                     Insumos sin procesar
│   └── processed/               Artefactos generados por el script de preparación
├── scripts/
│   └── prepare_dashboard_data.py  Preparación de datos (build offline)
└── dashboard/                   Paquete de la aplicación
    ├── data_loader.py           Carga cacheada de datos
    ├── state.py                 Gestión de la selección (st.session_state)
    ├── maps.py                  Mapa coroplético principal (Folium)
    └── panels/
        ├── _common.py           Utilidades compartidas (bandas train/val/test)
        ├── time_series.py       Panel de serie temporal
        ├── gender_gap.py        Panel de brecha de género
        ├── model_compare.py     Panel de comparación de modelos
        └── territorial.py       Panel de contexto territorial (país)
```

---

## Notas técnicas

- **Fuente de datos**: Eurostat, dataset `yth_empl_110` (*Youth unemployment rate
  by NUTS 2 region*), 2016–2025, 33 países, 371 entidades (33 país + 101 NUTS-1 +
  237 NUTS-2). Geometrías: GISCO NUTS 2024.
- **Modelos**: partición temporal estricta (train 2016–2022 / val 2023 / test
  2024–2025). El Random Forest es el de referencia (R² test = 0,720).
- **Media UE-27**: promedio no ponderado de las tasas nacionales de los 27
  estados miembro (se excluyen CH, IS, NO, TR, RS, MK). El conjunto está validado
  contra el flag `EU_STAT` del propio GeoJSON de GISCO.
- **CRS**: el GeoJSON de origen está en EPSG:3035 (LAEA Europa); el script lo
  reproyecta a EPSG:4326 (WGS84), requerido por Leaflet/Folium.
- **Reproducibilidad**: `data/processed/manifest.json` registra versiones,
  conversión de CRS, conciliación geometría↔datos y validación de EU-27.
