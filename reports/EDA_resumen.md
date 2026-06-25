# Fase EDA — yth_empl_110 (dataset modelable permisivo)

> Análisis exploratorio sobre `yth_empl_110_modelable.parquet` (50.048
> filas, periodo 2016–2025, 33 países, 371 entidades geográficas).
> Los hallazgos se redactan en clave de input para el preprocesado y
> el modelado posterior. Material directamente integrable en el
> Capítulo 4 de la memoria (Identificación de requisitos).

## 1. Variable objetivo

La tasa de desempleo juvenil presenta una distribución **fuertemente
asimétrica a la derecha**, con una larga cola que llega hasta valores
extremos del 90 %. Esto es esperable: la variable está acotada
inferiormente en 0 pero no superiormente, y los cruces más
desagregados (cohortes pequeñas en regiones meridionales) pueden
alcanzar valores muy altos por efecto del denominador.

| Estadístico    | Valor   |
|----------------|---------|
| n (con valor)  | 48.938  |
| media          | 18,0 %  |
| mediana        | 15,1 %  |
| desv. típica   | 11,75   |
| mínimo         | 0,9 %   |
| p25            | 9,4 %   |
| p75            | 23,3 %  |
| p95            | 41,7 %  |
| p99            | 57,3 %  |
| máximo         | 90,7 %  |

**Implicación para el preprocesado**:

* Para los modelos lineales (Ridge) conviene evaluar una
  **transformación log-1p del target** (`y' = log(1 + y)`). El
  histograma de log(1+tasa) es casi simétrico, lo que protege a
  Ridge frente a las predicciones extremas y suele mejorar el
  RMSE/MAE.
* Random Forest y MLP son menos sensibles a la asimetría, pero
  benefician igualmente de un target acotado.

## 2. Evolución temporal

| Año  | Media (%) | Mediana (%) | std   | n     |
|------|----------:|------------:|------:|------:|
| 2016 | 23,5      | 19,2        | 15,7  | 1.282 |
| 2017 | 22,0      | 18,3        | 15,0  | 1.278 |
| 2018 | 20,6      | 17,1        | 14,3  | 1.249 |
| 2019 | 20,3      | 17,4        | 13,5  | 1.253 |
| 2020 | 21,9      | 18,6        | 14,1  | 1.243 |
| 2021 | 21,2      | 17,6        | 14,1  | 1.254 |
| 2022 | 18,8      | 15,7        | 12,8  | 1.228 |
| 2023 | 18,1      | 15,3        | 11,4  | 1.225 |
| 2024 | 17,6      | 14,8        | 11,1  | 1.232 |
| 2025 | 17,6      | 14,8        | 10,8  | 1.199 |

Observaciones:

* **Hay una tendencia descendente clara**: la tasa media UE cae de
  23,5 % en 2016 a 17,6 % en 2025.
* **El shock COVID es notable pero modesto**: ~+1,6 puntos en 2020
  respecto a 2019. Los mecanismos de protección al empleo (ERTE en
  España, Kurzarbeit en Alemania, equivalentes europeos) amortiguaron
  el impacto. El shock se observa con más claridad en hombres
  jóvenes que en mujeres (probable efecto sectorial: hostelería,
  comercio).
* **La dispersión cae con el tiempo**: std de 15,7 → 10,8. Las
  diferencias entre países/regiones se han ido reduciendo durante
  el periodo, lo que es una observación interesante para la
  discusión socioeconómica de la memoria.

**Implicación para el modelado**: existe una **tendencia temporal
estructural** que el modelo debe capturar. Esto refuerza la decisión
de incluir `year` como feature numérica. Pero también obliga a
**vigilar el overfitting al periodo**: cualquier modelo entrenado
hasta 2022 va a observar un mundo de tasas más altas y va a tender
a sobreestimar 2024-2025. Esto se mitigará en el split temporal
del Capítulo 5.

## 3. Heterogeneidad geográfica

El patrón de tasas es **muy heterogéneo entre países**, con una
estructura clara de gradiente sur-norte y periferia-centro:

| Top 5 (mayor tasa media) | Media (%) | Bottom 5 (menor tasa media) | Media (%) |
|---|---:|---|---:|
| Macedonia del Norte (MK) | 36,5 | Alemania (DE)   | 6,3 |
| Grecia (EL)              | 34,1 | Países Bajos (NL) | 7,2 |
| España (ES)              | 32,7 | Suiza (CH)      | 7,3 |
| Italia (IT)              | 29,4 | Bulgaria (BG)   | 8,8 |
| Serbia (RS)              | 27,3 | Malta (MT)      | 9,2 |

El factor `country_code` explica una parte muy sustancial de la
varianza del target. **Esto es importante para la elección de
modelos**: el componente geográfico no es lineal en `year`, hay
interacciones país × año fuertes (Rumanía sube hasta 2025 mientras
España baja, por ejemplo), lo que sugiere que **Random Forest y MLP
deberían superar a Ridge** en este dataset.

La variabilidad **intra-país** entre regiones NUTS-2 también es
elevada: en Italia el rango entre la región mejor y la peor supera
los 70 puntos porcentuales; en España y Grecia, también muy altos.
Esto valida la decisión de trabajar a nivel sub-nacional.

## 4. Brecha de género

Un hallazgo socioeconómicamente potente para la memoria: la brecha
de género **no es uniforme en Europa** — es **bimodal**:

* **Países con mujeres más afectadas** (gap F − M > 0): Grecia
  (+9,1), Turquía (+7,0), Croacia (+6,2), Italia (+4,3), Serbia
  (+4,1), Eslovenia (+3,1), Portugal (+2,4), España (+1,8). Patrón
  Europa meridional / Balcanes.
* **Países con hombres más afectados** (gap F − M < 0): Estonia
  (−8,8), Lituania (−6,9), Chipre (−6,1), Malta (−5,8), Bélgica
  (−2,8). Patrón Báltico + algunos países pequeños.

Este patrón está documentado en la bibliografía del TFM (O'Reilly et
al., 2015; Eurostat 2023) y sugiere que un modelo que use sólo `sex`
como variable global no será suficiente: hace falta capturar la
**interacción sex × country**, lo cual los árboles harán de forma
natural y la regresión lineal sólo si se introducen términos de
interacción explícitos.

## 5. Validación de la decisión: agregados vs desagregados

Sobre 1.840 pares (geo, año, edad) con `Total`, `Females` y `Males`
observados:

| Métrica de la diferencia `T − (F+M)/2` | Valor |
|----------------------------------------|------:|
| mediana                                | 0,00  |
| media                                  | −0,11 |
| desviación típica                      | 0,38  |
| mínimo                                 | −4,55 |
| máximo                                 | 0,90  |

La diferencia es **muy pequeña en la mayoría de casos** (mediana
exactamente cero, IQR entre −0,15 y +0,05), pero **no nula**: en
casos concretos llega a −4,55 puntos, lo que refleja la
ponderación poblacional. La correlación Pearson entre las tasas
de hombres y mujeres a nivel país es **r = 0,946**, muy alta pero
no perfecta.

**Conclusión**: la decisión de mantener cohortes agregadas en el
dataset principal queda validada empíricamente:

* Si los agregados fueran *idénticos* a la media de los
  desagregados, no aportarían información y eliminarlos sería
  inocuo.
* Como **no lo son**, eliminarlos perdería información real
  (pequeña en magnitud pero sistemática), y además sesgaría la
  cobertura geográfica como ya vimos en la fase ETL.

## 6. Correlaciones entre cohortes

La matriz de correlaciones entre las seis cohortes desagregadas
(F/M × {15-19, 20-24, 25-29}) muestra correlaciones **muy altas**
entre todas:

* Todas las correlaciones están entre 0,64 y 0,94.
* Las correlaciones más altas son **dentro del mismo sexo en
  edades adyacentes** (M_20-24 ↔ M_25-29 = 0,94; F_20-24 ↔
  F_25-29 = 0,94).
* Las correlaciones más bajas son **entre cohortes "distantes"**
  (F_25-29 ↔ M_15-19 = 0,64).

**Implicación crítica para los modelos**:

* **Multicolinealidad alta** entre features derivadas de la
  cohorte. Si en algún momento se construye un dataset
  "ensanchado" (cada cohorte como columna), la regresión lineal
  ordinaria estaría mal condicionada y **Ridge es la elección
  apropiada** (no OLS). Esto refuerza la elección del baseline.
* RF maneja la multicolinealidad sin problema pero su *feature
  importance* puede repartirse entre features correlacionadas, lo
  cual conviene mencionar en la discusión.
* MLP no se ve afectado teóricamente, pero requiere regularización
  (dropout o weight decay) para no aprender estructura redundante.

## 7. Autocorrelación temporal

Para cada serie `(geo, sex, age)` se calcula la autocorrelación con
lag 1. Resultados sobre 182 series:

| Estadístico    | Valor |
|----------------|------:|
| media          | 0,38  |
| mediana        | 0,38  |
| std            | 0,37  |
| mínimo         | −0,79 |
| máximo         | 0,99  |

La autocorrelación es **moderada** y muy heterogénea. Algunas
series son casi una caminata aleatoria (lag-1 ≈ 0); otras tienen
fuerte persistencia (lag-1 > 0,9).

**Implicación para el modelado**: añadir un lag explícito como
feature (`unemp_rate_lag1`) podría aportar señal, pero también
introduce problemas (qué hacer con el primer año, qué hacer en
inferencia para regiones nuevas). Para el PoC se mantiene `year`
como única feature temporal; los lags quedan como mejora propuesta
para la fase siguiente del TFM.

## 8. Outliers

Aplicando el criterio IQR clásico (Q3 + 1,5·IQR = 44,15 %):

* **1.947 observaciones outlier** (3,98 % del total).
* El **máximo observado es 90,7 %**.
* Los outliers se concentran abrumadoramente en la cohorte
  **F + Y15-19** en regiones italianas del sur (ITF, ITG = Mezzogiorno
  + Islas) y españolas (ES7 = Canarias, ES43 = Extremadura, ES64 =
  Ceuta).

**Naturaleza de estos outliers**: son **reales pero
muestralmente frágiles**. En el grupo mujeres 15-19 años, la
mayoría de la población está en formación. La población activa
(denominador de la tasa) es muy pequeña, y unas pocas personas
paradas pueden generar tasas del 80–90 %. Eurostat publica el
valor pero acompaña frecuentemente con flag `u` (baja fiabilidad).

**Política para el modelado**:

* **No se eliminan** del dataset. Eliminar outliers significativos
  introduciría sesgo selectivo.
* Sí se reportarán métricas **con y sin** las observaciones de
  `flag_u = 1` en la evaluación final, como sanity check.
* Para Ridge específicamente, la transformación log-1p del target
  (sección 1) atenúa naturalmente el peso de estos casos.

## 9. Comportamiento del target según flags de calidad

| Flag activo | n      | media (%) | mediana (%) | Sin flag: media | Sin flag: mediana |
|-------------|-------:|----------:|------------:|----------------:|------------------:|
| `flag_u`    | 10.644 | 16,18     | 11,4        | 18,55           | 15,9              |
| `flag_b`    | 6.653  | 18,16     | 14,7        | 18,02           | 15,2              |
| `flag_d`    | 4.987  | 21,48     | 18,5        | 17,65           | 14,6              |

* Las observaciones con **baja fiabilidad (`u`)** tienden a tasas
  **menores** que las observaciones limpias (16,2 % vs 18,5 %). No
  es contradicción: las muestras pequeñas pueden producir tanto
  valores muy altos como muy bajos, pero la dispersión es mayor.
* Las observaciones con **definición distinta (`d`)** son
  sistemáticamente **más altas** (21,5 % vs 17,7 %). Esto sugiere
  que el cambio metodológico mueve la medida hacia arriba en los
  países afectados.
* Las **rupturas de serie (`b`)** no muestran sesgo apreciable en
  media: están distribuidas de forma simétrica en la distribución.

Esto **confirma la decisión de exponer los flags al modelo como
features** en lugar de filtrarlos: cada flag aporta información
distinta y no redundante con las demás variables.

## 10. Implicaciones consolidadas para la fase de modelado

| Decisión a tomar                       | Recomendación derivada del EDA |
|----------------------------------------|--------------------------------|
| Transformación del target              | Probar `log1p(unemp_rate)` para Ridge, opcional para RF/MLP |
| Features temporales                    | `year` numérica + ausencia de lags en el PoC; lags como mejora futura |
| Encoding de `country_code`             | One-hot (33 categorías es manejable) |
| Encoding de `geo` (NUTS detallado)     | Target encoding (371 categorías es demasiado para one-hot) o agrupado a `geo_level` |
| Tratamiento de cohortes                | Mantener `sex`, `age` y los flags `is_aggregate_*` |
| Tratamiento de outliers                | No eliminar. Reportar métricas con/sin `flag_u` |
| Split de validación                    | Temporal estricto: 2016-2022 train, 2023 val, 2024-2025 test |
| Métricas principales                   | MAE, RMSE, R² ; reportar también por subgrupos (sexo, edad, country_level) |
| Baseline esperado                      | Ridge sobre target en log debería dar R² ~0,7-0,8; RF y MLP deberían superarlo |

## 11. Salidas del EDA

```
figures/eda/
├── 02_distribution_target.png
├── 03_temporal_evolution.png
├── 04_country_ranking.png
├── 04_country_year_heatmap.png
├── 05_gender_gap.png
├── 06_aggregate_vs_disaggregate.png
├── 08_cohort_correlation.png
└── 09_flag_target_boxplots.png

reports/eda/
├── 01_global_describe.csv
├── 01_describe_by_year.csv
├── 01_describe_by_sex_age.csv
├── 01_describe_by_country.csv
├── 03_temporal_series.csv
├── 04_country_ranking.csv
├── 04_intra_country_spread.csv
├── 05_gender_gap.csv
├── 05_age_gap.csv
├── 06_T_minus_simplemean.csv
├── 07_outliers_summary.csv
├── 07_outliers_top30.csv
├── 07_outliers_by_group.csv
├── 08_cohort_correlation.csv
├── 08_lag1_autocorrelation.csv
└── 09_flag_distribution_target.csv
```

## 12. Próximo paso

Pasar a la fase de **preprocesado para modelado**:

1. Construcción del pipeline scikit-learn con `ColumnTransformer`:
   * One-hot para `country_code`, `sex`, `age`, `geo_level`
   * Target encoding o agrupación para `geo`
   * Passthrough para `year`, `is_aggregate_*`, `flag_*`
   * Transformación log1p del target (opcional, comparada)
2. Definición del split temporal estricto.
3. Implementación de los tres modelos con configuraciones
   sensatas pero sin hyperparameter tuning agresivo (eso queda para
   una segunda iteración).
4. Evaluación con métricas comunes y desgloses por subgrupo.
