# Análisis y estimación del desempleo juvenil en la Unión Europea

**Trabajo Fin de Máster — Máster Universitario en Inteligencia Artificial (UNIR)**
TFM Tipo 2 (Desarrollo Software) · Autor: Víctor Estébanez González

> *«Análisis y estimación del desempleo juvenil en la Unión Europea mediante
> técnicas de aprendizaje automático y datos abiertos de Eurostat».*

---

## 1. Descripción

Este proyecto construye, de extremo a extremo, una solución de ciencia de datos
para **estimar la tasa de desempleo juvenil en las regiones europeas** a partir
de datos abiertos de Eurostat. El trabajo cubre el ciclo completo:

1. **ETL** del indicador *Youth unemployment rate by NUTS 2 region*
   (Eurostat, código `yth_empl_110`, periodo 2016–2025): lectura, limpieza,
   tipado, análisis de valores ausentes y de los *flags* de calidad
   (`b` ruptura serial, `d` definición distinta, `u` baja fiabilidad).
2. **Análisis exploratorio (EDA)**: evolución temporal, ranking por país,
   brecha de género, heterogeneidad territorial y autocorrelación.
3. **Preprocesado y partición temporal** (sin fuga de información):
   entrenamiento 2016–2022, validación 2023, test 2024–2025.
4. **Modelado comparativo** de cuatro enfoques de complejidad creciente:
   un *baseline* ingenuo (persistencia regional), regresión lineal regularizada
   (**Ridge**), **Random Forest** y una red neuronal multicapa (**MLP**).
5. **Análisis de robustez** del mejor modelo bajo un criterio de datos
   permisivo frente a uno estricto.
6. **Dashboard interactivo** *map-first* en **Streamlit** para explorar datos
   reales y predicciones sobre un mapa coroplético de regiones NUTS-2.

### Resultado principal

El **Random Forest** es el modelo más competitivo en el conjunto de test,
confirmando que la heterogeneidad país × año y la bimodalidad de la brecha de
género no son capturables por un modelo lineal aditivo:

| Modelo            | MAE (test) | RMSE (test) | R² (test) |
|-------------------|:----------:|:-----------:|:---------:|
| Baseline ingenuo  |   4.69     |    6.81     |   0.437   |
| Ridge             |   4.23     |    6.15     |   0.541   |
| **Random Forest** | **3.30**   |  **4.80**   | **0.720** |
| MLP               |   4.29     |    6.24     |   0.526   |

Las métricas completas (por año, sexo, edad y nivel geográfico) están en
`reports/tables/models/` y el informe consolidado en
`reports/Estudio_comparativo_modelos.md`.

---

## 2. Estructura del proyecto

```
TFM/
├── README.md                  ← este archivo
├── requirements.txt           ← dependencias del pipeline (ETL/EDA/modelos)
├── .gitignore
│
├── data/
│   ├── raw/                   ← datos brutos de Eurostat (.csv) y GeoJSON GISCO
│   └── processed/            ← datasets limpios, modelables, splits y predicciones
│       └── strict/           ← splits del análisis de robustez (criterio estricto)
│
├── src/                       ← código del pipeline (scripts reproducibles)
│   ├── etl.py                       Extract-Transform-Load del indicador yth_empl_110
│   ├── build_modelable.py           construcción del dataset modelable
│   ├── eda.py                       análisis exploratorio
│   ├── figures_missingness.py       figuras de valores ausentes
│   ├── preprocessing.py             partición temporal + preprocessor
│   ├── target_transform_analysis.py estudio de transformaciones del target
│   ├── baseline_naive.py            modelo 0: persistencia regional (baseline)
│   ├── model_ridge.py               modelo 1: Ridge
│   ├── model_rf.py                  modelo 2: Random Forest (mejor)
│   ├── model_mlp.py                 modelo 3: red neuronal multicapa
│   └── run_robustness_strict.py     análisis de robustez permisivo vs estricto
│
├── models/                    ← artefactos serializados (preprocessor, modelos .joblib)
│
├── reports/
│   ├── ETL_resumen.md         ← informes técnicos por fase
│   ├── EDA_resumen.md
│   ├── Estudio_comparativo_modelos.md
│   ├── figures/              ← todas las figuras (eda, models, preprocessing, robustness)
│   └── tables/               ← todas las tablas de resultados (.csv)
│
├── dashboard/                 ← aplicación Streamlit (map-first, NUTS-2)
│   ├── app.py
│   ├── config.py
│   ├── dashboard/            ← módulos (data_loader, maps, paneles, estado)
│   ├── scripts/             ← preparación de datos del dashboard
│   ├── data/                ← insumos (raw) y artefactos optimizados (processed)
│   ├── requirements.txt     ← dependencias PROPIAS del dashboard
│   └── README.md            ← guía detallada del dashboard
│
├── notebooks/                 ← reservado para exploración interactiva (ver README)
│
└── docs/                      ← memoria del TFM y material de apoyo
    ├── memoria_final_revisada.docx
    ├── memoria_sin_terminar.docx
    ├── propuesta_ampliacion_datasets.md
    └── bibliografia/         ← bibliografía (PDF)
```

---

## 3. Instalación

Requiere **Python 3.12**. Se recomienda un entorno virtual.

```bash
git clone <URL-del-repositorio>
cd TFM

python -m venv .venv                # Windows: py -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\activate

pip install -r requirements.txt
```

> El **dashboard** tiene dependencias propias (Streamlit, Folium, Plotly…).
> Instálalas por separado con `pip install -r dashboard/requirements.txt`,
> preferiblemente en su propio entorno virtual.

---

## 4. Ejecución del pipeline (ETL → modelos)

Todos los scripts se ejecutan desde la **raíz del repositorio** y resuelven sus
rutas automáticamente. Orden recomendado:

```bash
# 1. ETL: del CSV bruto de Eurostat al dataset limpio
python src/etl.py

# 2. Construcción del dataset modelable (permisivo y estricto)
python src/build_modelable.py

# 3. Análisis exploratorio (figuras + tablas en reports/)
python src/eda.py
python src/figures_missingness.py
python src/target_transform_analysis.py

# 4. Preprocesado: partición temporal + preprocessor (-> models/)
python src/preprocessing.py

# 5. Modelos (baseline + tres familias)
python src/baseline_naive.py
python src/model_ridge.py
python src/model_rf.py
python src/model_mlp.py

# 6. Análisis de robustez (permisivo vs estricto)
python src/run_robustness_strict.py
```

Cada fase escribe sus salidas en `data/processed/`, `models/` y `reports/`
(`figures/` y `tables/`). El repositorio ya incluye los datos procesados y los
informes generados, de modo que puedes inspeccionar los resultados sin volver a
ejecutar todo el pipeline.

**Nota sobre los datos brutos:** los CSV de Eurostat en `data/raw/` se descargan
del portal de Eurostat (indicadores `yth_empl_*`, `lfsa_etgar`, `lfst_r_lfu3rt`,
`edat_lfse_20`). El ETL parte de `data/raw/yth_empl_110$defaultview_linear_2_0.csv`.

---

## 5. Ejecución del dashboard (Streamlit)

```bash
cd dashboard
python -m venv .venv && source .venv/bin/activate    # Windows: .\.venv\Scripts\activate
pip install -r requirements.txt

# (opcional) regenerar los artefactos optimizados del mapa
python scripts/prepare_dashboard_data.py

# levantar la aplicación
streamlit run app.py
# o con el entorno activado
py -3 -m streamlit run app.py
```

La app abre en `http://localhost:8501`. Un mapa coroplético de regiones NUTS-2
actúa como navegación principal: al seleccionar una región se despliegan paneles
con la serie temporal, la brecha de género, la comparación de los cuatro modelos
y el contexto territorial por país. Consulta `dashboard/README.md` para el
detalle completo de insumos y opciones.

---

## 6. Fuentes de datos

- **Eurostat** — indicador principal `yth_empl_110` (*Youth unemployment rate by
  NUTS 2 region*) y datasets complementarios de la encuesta de población activa.
- **GISCO (Eurostat)** — geometrías administrativas NUTS 2024
  (`NUTS_RG_20M_2024_3035.geojson`, EPSG:3035).

Datos abiertos bajo las condiciones de reutilización de Eurostat.

---

## 7. Documentación

La memoria del TFM y el material de apoyo se encuentran en `docs/`. Los informes
técnicos por fase (`reports/*.md`) documentan las decisiones metodológicas de
ETL, EDA y modelado y son directamente integrables en los capítulos de la
memoria.
