# Fase ETL — yth_empl_110

> Documento técnico generado automáticamente al término del proceso ETL.
> Su contenido puede integrarse, con la redacción adecuada, en los
> capítulos 4 (Identificación de requisitos) y 5 (Descripción de la
> herramienta software desarrollada) de la memoria del TFM.

## 1. Dataset escogido para la prueba de concepto

| Atributo            | Valor                                                           |
|---------------------|-----------------------------------------------------------------|
| Código Eurostat     | `yth_empl_110`                                                  |
| Nombre              | *Youth unemployment rate by NUTS 2 region*                      |
| Unidad              | Porcentaje (PC)                                                 |
| Frecuencia          | Anual (A)                                                       |
| Variable objetivo   | `unemp_rate` — tasa de desempleo juvenil                        |
| Dimensiones         | `geo`, `sex` (F/M/T), `age` (6 grupos), `year`                  |
| Periodo             | 2016 – 2025 (10 ciclos anuales)                                 |
| Filas brutas        | 79.884                                                          |

## 2. Decisiones de la fase Transform

* **Reducción a 6 columnas funcionales**: `geo`, `sex`, `age`, `year`,
  `unemp_rate`, `flag`. Se descartan las parejas etiqueta/código
  duplicadas, las constantes (`freq=A`, `unit=PC`) y `CONF_STATUS`,
  que está completamente vacía en este dataset.
* **Tipado explícito**: variables dimensionales como `category` (para
  eficiencia y compatibilidad con scikit-learn / pandas), `year`
  como `int16`, `unemp_rate` como `float64`.
* **Descomposición de flags**: los flags multi-letra de Eurostat
  (`b`, `bd`, `bdu`, `bu`, `d`, `du`, `u`) se descomponen en tres
  variables binarias `flag_b` (ruptura serial), `flag_d` (definición
  distinta) y `flag_u` (baja fiabilidad). Esto permite usarlas como
  *features* en los modelos, exponiendo la calidad del dato al modelo
  en lugar de filtrarla en silencio.
* **Variables derivadas geográficas**: `geo_level` (`country`,
  `nuts1`, `nuts2`) según la longitud del código y `country_code`
  (los dos primeros caracteres del código `geo`).
* **Variables derivadas de redundancia**: `is_aggregate_age` (1 si la
  cohorte de edad es agregado: 15-24, 20-29 o 15-29) y
  `is_aggregate_sex` (1 si `sex = T`). Útiles para construir el
  subset modelable sin leakage.

## 3. Hallazgos del análisis de missingness

La fase ETL **no imputa** valores ausentes. Los resultados se
exponen aquí para justificar más adelante la estrategia de filtrado.

### 3.1 Cifras globales

| Indicador                          | Valor    |
|------------------------------------|----------|
| Filas totales                      | 79.884   |
| Valores ausentes (`unemp_rate` NA) | 23.569 (**29,50 %**) |
| Observaciones con flag `u`         | 38.309 (**47,96 %**) |
| Observaciones con flag `b`         | 11.466 (**14,35 %**) |
| Observaciones sin flag alguno      | 33.278 (**41,66 %**) |

El dato realmente importante no es el 29,5 % de NA, sino que **sólo
el 41,7 % de las filas vienen sin ningún flag de calidad**.

### 3.2 Patrón geográfico

El missingness está casi totalmente concentrado en el nivel
regional. A nivel nacional el dataset es excelente.

| Nivel        | Filas   | % NA    |
|--------------|---------|---------|
| `country`    | 6.084   | 2,61 %  |
| `nuts1`      | 20.736  | 17,66 % |
| `nuts2`      | 53.064  | **37,21 %** |

Países con mayor opacidad (% NA agregado entre todas sus
regiones NUTS):

* Alemania (DE): **75,4 %**
* Polonia (PL): 60,4 %
* Portugal (PT): 58,0 %
* Bulgaria (BG): 57,5 %
* Noruega (NO): 53,8 %

Países con mayor transparencia: Turquía (0,5 %), Macedonia del Norte
(0 %), Serbia (0,9 %), Croacia (1,1 %), Estonia (2,8 %), España
(6,0 %).

> *Observación para la memoria*: la opacidad de Alemania no es
> aleatoria. Refleja la política de difusión de la oficina
> estadística alemana (Destatis), que suprime celdas pequeñas por
> motivos de fiabilidad estadística y privacidad.

### 3.3 Patrón sexo × edad (sólo regiones NUTS-2)

| Cohorte               | % NA    |
|-----------------------|---------|
| Mujeres, 15-19 años   | **68,7 %** |
| Hombres, 15-19 años   | 63,6 %  |
| Mujeres, 25-29 años   | 53,9 %  |
| Mujeres, 20-24 años   | 52,2 %  |
| Total, 15-29 años     | 10,4 %  |

El patrón es coherente con un mecanismo de censura por tamaño
muestral: cuanto más joven y más estrecho el grupo, menor es la
muestra y mayor la probabilidad de que Eurostat no publique el dato.
El missingness es por tanto **MAR** (Missing At Random condicionado
a las dimensiones observadas), no MCAR.

### 3.4 Evolución temporal

| Año  | % NA   |
|------|--------|
| 2016 | 20,5 % |
| 2020 | 32,5 % |
| 2023 | 33,3 % |
| 2025 | 33,6 % |

El missingness ha crecido sistemáticamente. Una hipótesis razonable
es la entrada en vigor del nuevo reglamento marco de estadísticas
sociales europeas (IESS) en 2021, que homogeneizó criterios de
fiabilidad mínima entre Estados.

### 3.5 Cobertura temporal por serie

De las 7.866 series posibles (`geo × sex × age`):

* 4.322 series tienen los 10 años observados (54,9 %).
* 386 series tienen 9 años.
* 1.053 series tienen 4 años o menos.

Esto valida la estrategia de filtrar series con cobertura mínima
para la PoC en lugar de imputar.

## 4. Construcción de los datasets modelables

Se generan **dos variantes** que se usarán de forma complementaria
en la fase de modelado:

### 4.1 Variante PERMISIVA — dataset principal del PoC

Mantiene todas las cohortes (incluidos los agregados de sexo
`T = Total` y los rangos acumulativos de edad `Y15-24`, `Y20-29`,
`Y15-29`). Los agregados se exponen al modelo mediante las
variables indicadoras `is_aggregate_age` e `is_aggregate_sex`,
dejando que sea el propio modelo el que aprenda a tratarlos.

> **Justificación del cambio respecto a una primera versión
> "estricta"**: dado que la variable objetivo es una tasa (no un
> conteo absoluto), `Total ≠ Females + Males` por construcción: las
> tasas se ponderan por la población activa correspondiente y por
> tanto el "leakage" entre filas agregadas y desagregadas es más
> débil de lo que parecía. Sacrificar tres cuartas partes de las
> filas para evitarlo era un coste desproporcionado para un PoC cuya
> prioridad es comparar pipelines (Ridge, RF, MLP).

Criterios aplicados:

| ID | Criterio                                          | Filas |
|----|---------------------------------------------------|-------|
| —  | Dataset limpio de partida                         | 79.884 |
| C1 | Sin agregados europeos (EU27_2020, EA20, …)       | 79.704 |
| C2 | Series con ≥ 7 años observados sobre 10 posibles  | **50.048** |

### 4.2 Variante ESTRICTA — robustness check

Sólo cohortes desagregadas (`sex ∈ {F, M}`, `age ∈ {Y15-19, Y20-24,
Y25-29}`). No se usa para entrenamiento principal, pero se reserva
como sanity check del capítulo de evaluación: si las tres familias
de modelos llegan a conclusiones cualitativas similares en ambas
variantes, la decisión metodológica gana solidez.

Criterios aplicados (mismos C1 y C2, más uno propio):

| ID | Criterio                                          | Filas  |
|----|---------------------------------------------------|--------|
| —  | Dataset limpio de partida                         | 79.884 |
| —  | Cohortes desagregadas (sex×age)                   | 26.628 |
| C1 | Sin agregados europeos                            | 26.568 |
| C2 | Series con ≥ 7 años observados                    | **12.884** |

### 4.3 Cifras finales

| Indicador             | Permisivo (principal) | Estricto (robustness) |
|-----------------------|----------------------:|----------------------:|
| Filas                 | 50.048                | 12.884                |
| Con `unemp_rate`      | 48.938 (97,8 %)       | 12.443 (96,6 %)       |
| Series únicas         | 5.009                 | 1.289                 |
| Países cubiertos      | 33                    | 33                    |
| Países (`country`)    | 33                    | 33                    |
| NUTS-1                | 101                   | 86                    |
| NUTS-2                | 237                   | 145                   |
| Filas con `is_aggregate_age` | 28.763         | 0                     |
| Filas con `is_aggregate_sex` | 18.952         | 0                     |
| Filas con `flag_u`    | 11.754                | 4.369                 |
| Filas con `flag_b`    | 6.828                 | 1.670                 |

> Es notable que la variante permisiva no sólo añade filas, sino
> también **geografía**: aparecen 15 NUTS-1 y 92 NUTS-2 adicionales
> respecto a la estricta. Son regiones donde Eurostat sólo publica
> cohortes agregadas (típicamente porque las desagregadas no
> superan el umbral de fiabilidad). Eliminarlas habría sesgado el
> dataset hacia las regiones grandes de Europa Occidental.

## 5. Política respecto al flag `u`

Aunque el 47,96 % de las filas tienen flag de baja fiabilidad,
**no se filtran**. La política metodológica es:

* Mantener los valores y exponer `flag_u` como variable indicadora
  al modelo.
* Reportar las métricas también restringidas al subset sin flag,
  para verificar que las conclusiones no dependen de las
  observaciones de baja fiabilidad.

## 6. Salidas de la ETL

```
data/
├── yth_empl_110_clean.parquet                (79.884 filas, todas las cohortes)
├── yth_empl_110_clean.csv                    (idem en CSV)
├── yth_empl_110_modelable.parquet            (50.048 filas, PERMISIVO — principal)
├── yth_empl_110_modelable.csv                (idem en CSV)
├── yth_empl_110_modelable_strict.parquet     (12.884 filas, ESTRICTO — robustness)
└── yth_empl_110_modelable_strict.csv         (idem en CSV)

reports/
├── ETL_resumen.md
├── missing_00_global.csv
├── missing_01_by_year.csv
├── missing_02_by_geo_level.csv
├── missing_03_by_country.csv
├── missing_04_by_sex_age.csv
├── missing_05_flag_counts.csv
├── missing_06_nuts2_by_sex_age.csv
└── modelable_summary.csv

figures/
├── 01_missing_by_year_geolevel.png
├── 02_missing_by_country.png
├── 03_missing_sex_age_heatmap.png
├── 04_flag_distribution.png
└── 05_coverage_per_series.png
```

## 7. Próximo paso

Con las dos variantes congeladas, la siguiente fase es el **EDA**
(distribuciones, evolución temporal por país, correlaciones entre
cohortes, posibles outliers) sobre el dataset permisivo, y a
continuación el **preprocesado para modelado**: codificación de
categóricas (one-hot para `country_code`, `sex`, `age`, `geo_level`;
*target encoding* opcional para el código `geo` completo), escalado
de numéricas, definición del split temporal 2016-2022 / 2023 /
2024-2025 y construcción del pipeline scikit-learn con los tres
modelos (Ridge, RandomForestRegressor, MLPRegressor).

La variante estricta se reserva para repetir la evaluación final
como **robustness check** que permita defender en la memoria que las
conclusiones no dependen de la presencia de cohortes agregadas en
el conjunto de entrenamiento.
