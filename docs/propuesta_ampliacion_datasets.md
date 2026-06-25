# Propuesta de ampliación del espacio de variables — Datasets complementarios de Eurostat

> Documento técnico para la fase siguiente del TFM tras el estudio
> comparativo de modelos sobre `yth_empl_110`. Recoge una propuesta
> razonada de datasets candidatos, su priorización, una estrategia
> de feature engineering y un diseño experimental para validar la
> ganancia incremental. Integrable en el Capítulo 6 (Evaluación) o
> en un capítulo nuevo de trabajo futuro.

---

## 1. Diagnóstico del cuello de botella actual

El estudio comparativo concluyó que **Random Forest** alcanza
R² = 0,720 en test, mientras que Ridge se queda en 0,541 y MLP en
0,526. La permutation importance del RF muestra que ~60 % de la
varianza explicada procede de la persistencia territorial (la
identidad de la región domina) y el resto de la combinación
demográfica + ciclo temporal. Las 14 features actuales — todas
identitarias o estructurales — **no contienen información
macroeconómica**, lo que se identificó explícitamente como
limitación en la sección 8.2 del informe comparativo.

El gap de R² entre Ridge (0,541) y RF (0,720), unos 18 puntos,
mide cuánta señal queda atrapada en interacciones no lineales
entre identificadores que el modelo lineal no puede leer. Buena
parte de esa señal **es macroeconómica latente**: el RF aprende
"qué es ser una región española del sur en 2020" sin que se le
hayan dado el PIB ni el IPC, simplemente leyendo el encoding
geográfico × tiempo. Si se inyecta directamente la señal
macroeconómica, **es razonable esperar que Ridge converja hacia
RF**, y que RF mejore sólo marginalmente. Este es el resultado
que va a estructurar las hipótesis experimentales más abajo.

---

## 2. Inventario y triaje de candidatos

Los datasets disponibles en el proyecto se clasifican en cuatro
*tiers* según la combinación granularidad geográfica × riesgo de
leakage × cobertura.

| Tier | Código Eurostat | Nombre | Granularidad geo | Granularidad temporal | Cobertura años | Riesgo leakage | Disponible | Prioridad |
|:----:|---|---|---|---|---|---|---|:----:|
| **S** | `yth_empl_030` | Tasa de empleo juvenil por NUTS-2 | NUTS-0/1/2 | Anual | 2016-2025 | Alto (corr −0,74) — exige lag | /mnt/project ✅ | 1 |
| **S** | `lfst_r_lfu3rt` | Tasa de paro general (15+) por NUTS-2 | NUTS-0/1/2 | Anual | 2016-2025 | Moderado (paro adulto vs juvenil) | A descargar | 2 |
| **S** | `nama_10r_2gdp` | PIB per cápita por NUTS-2 | NUTS-2 | Anual (t−1) | 2016-2023 publicado | Bajo | A descargar | 3 |
| **A** | `lfsa_etgardv_1081` | Empleo temporal por motivo (15-29) | País | Anual | 2016-2025 | Bajo (precariedad) | /mnt/project ✅ | 4 |
| **A** | `yth_empl_080` | Empleo a tiempo parcial involuntario % (15-29) | País | Anual | 2016-2025 | Bajo (sub-empleo) | /mnt/project ✅ | 5 |
| **A** | `prc_hicp_aind` | IPC armonizado anual (HICP) | País | Anual | 2016-2025 | Bajo | A descargar | 6 |
| **A** | `nama_10_gdp` | PIB país (crecimiento %) | País | Anual + Trimestral | 2016-2025 | Bajo | A descargar | 7 |
| **B** | `yth_empl_010` | Empleo juvenil por nivel educativo | País | Anual | 2016-2025 | Medio (mide ocupados, no parados) | /mnt/project ✅ | 8 |
| **B** | `edat_lfs_9912` | Población por nivel educativo (15-29) | NUTS-2 | Anual | 2016-2025 | Bajo | A descargar | 9 |
| **B** | `demo_r_d2jan` | Pirámide de población por NUTS-2 | NUTS-2/3 | Anual | 2016-2025 | Muy bajo | A descargar | 10 |
| **B** | `migr_pop1ctz` | Población por ciudadanía | País / NUTS-2 limitado | Anual | 2016-2025 | Bajo | A descargar | 11 |
| **B** | `lmp_expsumm` | Gasto en políticas activas de empleo | País | Anual | 2016-2023 | Bajo (es input, no output) | A descargar | 12 |
| **C** | `edat_lfse_20dv_1101` | Tasa NEET | País | Anual | 2016-2025 | **Alto** (NEET ⊃ parados) | /mnt/project ✅ | C: solo con lag |
| **C** | `yth_empl_130` | Paro de larga duración por NUTS-2 | NUTS-0/1/2 | Anual | 2016-2025 | **Crítico** (corr 0,88) | /mnt/project ✅ | C: solo con lag |
| **C** | `yth_empl_120` | Paro de larga duración país | País | Anual | 2016-2025 | **Crítico** (subconjunto de target) | /mnt/project ✅ | C: solo con lag |
| **C** | `yth_empl_090` | Paro juvenil por nivel educativo | País | Anual | 2016-2025 | **Crítico** (es target reagrupado) | /mnt/project ✅ | Descartado |
| **C** | `yth_empl_100` | Paro juvenil por país de nacimiento | País | Anual | 2016-2025 | **Crítico** (es target reagrupado) | /mnt/project ✅ | Descartado |
| **C** | `yth_empl_140` | Ratio de paro juvenil NUTS-2 | NUTS-0/1/2 | Anual | 2016-2025 | Medio (otro denominador) | /mnt/project ✅ | C: solo con lag |

Hay ocho candidatos **listos en el proyecto** y ocho más que
exigirían descarga adicional desde Eurostat. La descarga es
trivial (API JSON-stat o paquete `eurostat` en R / `pyjstat` en
Python), por lo que el coste de oportunidad es bajo y se
considera parte del trabajo.

---

## 3. Análisis detallado por dataset

### 3.1 Tier S — Alta prioridad, granularidad NUTS-2

#### 3.1.1 `yth_empl_030` — Tasa de empleo juvenil por NUTS-2

**Por qué es relevante.** Es el único dataset disponible que
replica exactamente la estructura `(geo NUTS-2, sex, age, year)`
del target. Mide el reverso económico del fenómeno: si el target
es "cuántos jóvenes activos no encuentran empleo", éste mide
"cuántos jóvenes de la población total tienen empleo". Las dos
tasas no son matemáticamente complementarias por la presencia de
la población inactiva — predominantemente estudiantes en este
grupo de edad —, lo que les da contenido informativo distinto.

**Relación con el target.** Negativa, con correlación empírica
medida sobre el join `(geo,sex,age,year)`: **−0,736** (21.196
pares). Captura tanto la inversa mecánica del fenómeno como la
absorción real del mercado laboral por la economía regional.

**Riesgo de leakage.** Alto si se usa con el mismo año. Una
tasa de empleo en `t` contiene buena parte de la información que
permite calcular la tasa de paro en `t`. **Mitigación obligada:
usar lag 1**, es decir, alimentar al modelo `emp_rate(t−1)` para
predecir `unemp_rate(t)`. Esto convierte la variable en un
predictor genuino sin colapsar el problema.

**Compatibilidad.** Idéntica al dataset actual. Mismo periodo
(2016-2025), mismas dimensiones, mismos códigos `geo`. El join
es trivial sobre `(geo, sex, age, year)`. Tras el lag, se pierde
el primer año (2016 → NaN), lo que reduce TRAIN de 34.472 a
~31.000 filas: aceptable.

#### 3.1.2 `lfst_r_lfu3rt` — Tasa de paro general 15+ por NUTS-2

**Por qué es relevante.** Es la variable macro-laboral por
excelencia a nivel regional. La hipótesis económica robusta
es que el paro juvenil se mueve con coeficiente > 1 sobre el
paro adulto (el famoso efecto "los jóvenes son la variable de
ajuste"). Inyectar el paro general permite al modelo separar
el componente cíclico del estructural.

**Relación esperada.** Positiva y fuerte. Probablemente la
*feature* con mayor importancia incremental.

**Riesgo de leakage.** Moderado. El paro 15+ incluye el paro
15-29, pero el primero está dominado por los grupos 25-64 (mayor
peso poblacional). Para máxima rigurosidad recomiendo construir
una versión "ex-juvenil" restando manualmente la cohorte 15-24
(`une_rt_a_h` ya lo desagrega), pero la versión sin restar es
funcionalmente útil con lag.

**Compatibilidad.** Idéntica granularidad NUTS-2. Misma
frecuencia anual. Es una de las series Eurostat mejor cubiertas:
prácticamente sin missings en NUTS-2 para el periodo.

#### 3.1.3 `nama_10r_2gdp` — PIB per cápita regional NUTS-2

**Por qué es relevante.** Toda la literatura del corpus (Berruezo
2024, Simionescu & Cifuentes-Faura 2022, O'Reilly et al. 2015,
Dunsch 2017) coincide en que el PIB es **el** predictor exógeno
canónico del paro juvenil. La elasticidad estimada en Berruezo
(2024) es −0,196 para hombres y −0,145 para mujeres, números
consistentes con la ley de Okun.

**Relación con el target.** Negativa, con retardo. El PIB de `t`
afecta al paro de `t`, pero más fuertemente al de `t+1` por la
inercia de los contratos. Conviene incorporar `gdp(t−1)` y
`gdp_growth(t−1)`.

**Riesgo de leakage.** Bajo. El PIB no se publica al final del
año, sino con retardo de 8-12 meses para NUTS-2, lo que en la
práctica obliga a usar lag de todas formas.

**Compatibilidad.** Granularidad NUTS-2 idéntica. Limitación:
la publicación NUTS-2 va dos años por detrás (al cierre 2025
sólo hay PIB regional hasta 2023). Esto crea un problema
operativo serio para 2024-2025 en test: o bien se imputa la
extensión del PIB regional con el PIB nacional, o bien se acepta
una versión "agnóstica del último año" del feature.

### 3.2 Tier A — Alta prioridad, granularidad país

#### 3.2.1 `lfsa_etgardv_1081` — Empleo temporal por motivo (15-29)

**Por qué es relevante.** Mide la calidad del empleo juvenil
que sí existe. El motivo "no permanent job found" es un proxy
directo de precariedad estructural: regiones con muchos jóvenes
en contratos temporales involuntarios son típicamente regiones
con mayor probabilidad de transición a desempleo (efecto
"rotación").

**Variables incluidas.** Para cada (país, sexo, año) ofrece la
descomposición porcentual del empleo temporal por motivo:
education or training, job only available with temporary
contract, no permanent job found, no permanent job wanted,
probation, other. Total filas: 12.832.

**Relación con el target.** Positiva. La proporción "no permanent
job found" debería ser un predictor positivo de la tasa de paro
juvenil al año siguiente.

**Riesgo de leakage.** Bajo. Mide características del empleo,
no del desempleo. Las dos variables se mueven juntas por
condiciones macro comunes, pero ninguna es subconjunto de la
otra.

**Compatibilidad.** Granularidad país. Para integrarlo en un
dataset NUTS-2 hay que **broadcast** desde el país al conjunto
de regiones del país. Esto introduce dependencia de filas
dentro de un mismo país-año, lo que **viola el supuesto i.i.d.**
de la validación estándar y exige una estrategia de validación
agrupada (ver sección 8).

#### 3.2.2 `yth_empl_080` — Empleo a tiempo parcial involuntario %

**Por qué es relevante.** Es el indicador canónico de
sub-empleo. Un joven en jornada parcial involuntaria está
"parcialmente parado" desde la perspectiva económica. La
literatura (O'Reilly et al. 2015) identifica este indicador
como uno de los cinco rasgos críticos del paro juvenil
europeo.

**Variables incluidas.** Porcentaje del empleo a tiempo parcial
sobre el total del empleo juvenil, con desglose `Females /
Males / Total` y 6 cohortes de edad.

**Relación con el target.** Positiva, con retardo. El
sub-empleo en `t` predice paro en `t+1`.

**Riesgo de leakage.** Bajo. 33,4 % de missings (1.918 filas
sobre 5.742), concentrados en cohortes pequeñas (15-19 en
países con poca presencia juvenil en el mercado laboral). Tras
filtrar a cohortes con cobertura suficiente debería bajar a
~10 %.

#### 3.2.3 `prc_hicp_aind` — IPC armonizado anual

**Por qué es relevante.** La inflación afecta al desempleo
juvenil por dos canales: el ciclo Phillips clásico (a corto
plazo) y la erosión de salarios mínimos reales (a medio plazo,
particularmente relevante en países con SMI nominal congelado).

**Relación con el target.** Ambigua, dependiente del régimen.
Negativa durante expansiones, positiva durante shocks de oferta
(2022). Es precisamente esa ambigüedad la que aporta valor a un
modelo no lineal: el efecto depende del entorno.

**Riesgo de leakage.** Nulo.

**Compatibilidad.** País × año. Misma estrategia de broadcast
que `lfsa_etgardv_1081`.

#### 3.2.4 `nama_10_gdp` — PIB nacional (crecimiento real %)

**Por qué es relevante.** Versión nacional del PIB regional.
Útil como complemento (y como reemplazo en los años en que el
PIB NUTS-2 aún no se ha publicado).

**Compatibilidad.** Disponibilidad temprana, sin retardo
estructural. Se publica trimestralmente, lo que abre la
posibilidad de un agregado anual y de un proxy "PIB del primer
semestre" si el TFM exige predicción casi en tiempo real.

### 3.3 Tier B — Prioridad media

Listo los demás candidatos de forma más breve, ya que su
incorporación se justifica más por completitud teórica que por
ganancia esperada.

`yth_empl_010` (Empleo juvenil por nivel educativo) — mide la
composición educativa de los ocupados; valor incremental
limitado porque el nivel educativo regional ya estará capturado
por `edat_lfs_9912` con mejor granularidad geográfica.

`edat_lfs_9912` (Población por nivel educativo) — proporción de
jóvenes con educación terciaria a nivel NUTS-2; predictor robusto
de la elasticidad del paro a los shocks macroeconómicos.

`demo_r_d2jan` (Pirámide poblacional) — la proporción 15-29
sobre el total regional es un denominador estructural; regiones
envejecidas tienen mercados laborales juveniles distintos.

`migr_pop1ctz` (Población por ciudadanía) — la concentración de
población extranjera está correlacionada con sectores específicos
(hostelería, agricultura) que tienen ciclos laborales propios.

`lmp_expsumm` (Gasto en políticas activas de empleo) — input de
política pública. Valor predictivo discutible por el lag entre
gasto e impacto, pero relevante para la sección de interpretación.

### 3.4 Tier C — Riesgo de leakage crítico

#### 3.4.1 `yth_empl_130` — Paro de larga duración NUTS-2

El test empírico arroja una correlación de **0,880** sobre el
join `(geo, sex, age, year)`. El paro de larga duración es
**por construcción** un subconjunto del paro total: incluirlo
con el mismo año equivale a darle al modelo la mayor parte de
la respuesta. Sólo es admisible con **lag mínimo de 1 año**, y
aun así introduce circularidad porque el paro de larga duración
en `t−1` es matemáticamente derivable del paro corto plazo en
`t−2`. La recomendación es usarlo como **feature de razón**:
`lt_unemp_share = lt_unemp(t−1) / unemp(t−1)`, que ya no es
leakage del target sino una característica estructural del
mercado.

#### 3.4.2 `edat_lfse_20dv_1101` — Tasa NEET

NEET = jóvenes que ni trabajan ni estudian. Por construcción:
parados + inactivos no estudiantes. Hay solapamiento con el
target. Decisión: **usar sólo con lag**, y preferiblemente
recodificar como `neet_minus_unemp = neet(t−1) − unemp(t−1)`,
que aísla el componente de inactividad desanimada y es un
predictor genuinamente exógeno.

#### 3.4.3 `yth_empl_140` — Ratio de paro NUTS-2

Es el paro juvenil normalizado por la **población total**
(no por la población activa). La correlación con el target en
mismo año es 0,370. Aunque el numerador es el mismo (jóvenes
parados), el denominador distinto lo hace técnicamente
admisible como feature **complementaria** que aporta una
versión "no normalizada por inactividad" del fenómeno. Aun así,
recomiendo lag 1.

#### 3.4.4 Datasets descartados

`yth_empl_090` y `yth_empl_100` son simplemente el target
reagrupado por nivel educativo y país de nacimiento
respectivamente. Su inclusión sería leakage trivial. **Se
descartan**.

---

## 4. Riesgos transversales

### 4.1 Multicolinealidad

Si se introducen simultáneamente PIB, tasa de paro general,
tasa de empleo juvenil, NEET e IPC, varios pares estarán
correlacionados:

- `gdp_growth` × `unemp_general` ≈ −0,7 (curva de Okun)
- `emp_juv` × `neet` ≈ −0,9
- `unemp_general` × `unemp_juv_long_term` ≈ +0,8

Ridge es robusto al respecto, pero Random Forest, aunque
estable en predicción, distribuye la importancia entre
predictores correlacionados, lo que perjudica la
interpretabilidad. **Mitigación**: análisis de VIF antes del
entrenamiento, agrupación de features colineales mediante PCA
parcial, o selección por importancia permutacional sobre la
arquitectura final.

### 4.2 Data leakage

El riesgo más serio. Política transversal:

- **Todo feature exógeno se incorpora con lag mínimo de 1
  año** salvo aquellos que estructuralmente no contienen
  información del target (`demo_r_d2jan`, `prc_hicp_aind`).
- Los features identitarios (PIB en niveles, no en variación)
  pueden incluirse sin lag porque no responden al target.
- **Verificación experimental**: comparar la performance con
  y sin lag para detectar leakage residual. Si añadir un
  feature con lag 0 mejora muchísimo el R² pero con lag 1 no,
  el feature es leakage.

### 4.3 Sparsity

Los candidatos del tier A tienen 20-30 % de missings en
cohortes pequeñas. Política propuesta:

- **No imputar el valor** (no se sabe si está MAR, MCAR o MNAR).
- **Imputar la ausencia como una variable binaria** `is_missing_X`,
  preservando además un valor neutro (mediana del país × año) en
  la variable original. Random Forest aprovecha bien esta
  combinación.
- En entrenamiento de modelos lineales y MLP, descartar las
  filas con cualquier feature missing y reportar el tamaño del
  dataset filtrado.

### 4.4 Alineación temporal y publicación tardía

`nama_10r_2gdp` se publica con retardo de ~18 meses para NUTS-2.
En el momento de hacer la predicción de 2025 (cierre del TFM),
el PIB NUTS-2 disponible llega sólo hasta 2023. **Estrategia**:
construir dos variantes del dataset, una "academic" que asume
disponibilidad perfecta de todos los lags, y una "real-time"
que respeta los plazos efectivos de publicación. La memoria
debe reportar ambas — la primera para comparar con la
literatura, la segunda para defender la utilidad práctica.

### 4.5 Mismatch de granularidad geográfica

Los features país-año (Tier A) se *broadcast* a todas las NUTS-2
del país. Esto introduce dos problemas:

- **Inflación artificial del tamaño de muestra**: tres filas con
  el mismo valor de PIB nacional cuentan como tres observaciones
  pero contienen una sola unidad de información. La validación
  estándar (KFold aleatorio) puede sobrestimar la confianza.
- **Solución**: validación cruzada agrupada por país (`GroupKFold`
  con `country_code` como grupo), o partición temporal estricta
  como hasta ahora — esta última ya está implementada en el
  pipeline.

---

## 5. Priorización: hoja de ruta en cuatro oleadas

| Oleada | Objetivo | Datasets | Coste estimado | Mejora esperada R² |
|:------:|---|---|:--:|:--:|
| **W1** | Inyectar dinámica macro-regional | `yth_empl_030` (lag 1), `lfst_r_lfu3rt` (lag 1) | Bajo (W1.1 ya en local) | +0,04 a +0,08 |
| **W2** | Inyectar señal económica | `nama_10r_2gdp` (lag 1-2), `nama_10_gdp` (lag 0-1), `prc_hicp_aind` (lag 0-1) | Medio (descargas) | +0,03 a +0,06 |
| **W3** | Calidad del empleo y precariedad | `yth_empl_080`, `lfsa_etgardv_1081` (lag 1, broadcast) | Bajo (ya en local) | +0,01 a +0,03 |
| **W4** | Estructura demográfica y educativa | `edat_lfs_9912`, `demo_r_d2jan`, `migr_pop1ctz` | Medio (descargas) | +0,005 a +0,015 |

La mejora esperada total acumulada se sitúa entre **+0,08 y
+0,18 puntos de R²** sobre el 0,720 actual, lo que llevaría al
mejor modelo a R² ≈ 0,80-0,88 en test. Es una estimación
conservadora consistente con lo reportado en estudios análogos
de la literatura.

El orden tiene una lógica explícita: la oleada 1 tiene la
relación coste/beneficio óptima porque los datos ya están en
local y la mejora esperada es la mayor. La oleada 2 añade el
beneficio canónico (PIB) pero exige descargas y manejo del
retardo de publicación. Las oleadas 3 y 4 son refinamientos.

---

## 6. Estrategia de feature engineering

### 6.1 Transformaciones por familia

| Familia | Variables base | Transformaciones |
|---|---|---|
| Tasas (%) | `unemp_general`, `emp_juv`, `neet`, `lt_unemp_share` | Lag 1, lag 2; primera diferencia (`Δ`); media móvil 3 años |
| Niveles | `gdp_pc`, `population_share_youth` | `log(level)`, `growth_rate = (x_t − x_{t−1})/x_{t−1}`, lag 1-2 |
| Composición | `temp_employment_reasons`, `isced_distribution` | Ratios principales (e.g. `no_permanent_share`); HHI de concentración |
| Macroeconómicas globales | `gdp_growth`, `inflation` | Lag 0 y 1; **z-score relativo al país** (anomalía respecto al promedio del país); **diferencia con la media UE** (ciclo idiosincrático vs común) |
| Interacciones | combinaciones de las anteriores | `gdp_growth × is_southern_europe`, `inflation × pre_covid` |

### 6.2 Construcción explícita de variables derivadas

Algunas features deben construirse explícitamente porque
codifican hipótesis sustantivas:

- **`okun_residual`**: residuo de la regresión `unemp_general ~
  gdp_growth` por país. Captura la sensibilidad estructural
  específica del país al ciclo, separable del componente cíclico
  común.
- **`gender_gap_unemp_lag1`**: `unemp(female, t−1) − unemp(male,
  t−1)` por región. Captura la divergencia de género documentada
  en el EDA.
- **`urban_premium`**: para cada región NUTS-2, diferencia entre
  su tasa y la media del país. Recoge el efecto urbano-rural
  documentado en la literatura (regiones capitales vs
  periféricas).
- **`covid_recovery_speed`**: `(unemp(t−1) − unemp(2020)) /
  (unemp(2020) − unemp(2019))`. Mide cómo de rápido la región
  ha recuperado los niveles pre-pandemia.
- **`youth_bias_factor`**: `unemp_juv_country(t−1) /
  unemp_general_country(t−1)`. Multiplicador que captura la
  intensidad relativa con que el ciclo afecta a los jóvenes en
  cada país, conocido como "youth ratio" en la literatura.

### 6.3 Codificación de la dimensión país tras añadir features

El RF actual usa one-hot sobre `country_code` (33 países). Con
las nuevas features macroeconómicas, esta codificación se vuelve
redundante: el modelo ya puede distinguir España de Alemania por
sus niveles de PIB, paro general, etc. Conviene experimentar
con un dataset variante en el que `country_code` se elimina
después de extraer su información mediante las nuevas features,
para forzar al modelo a aprender relaciones macroeconómicas
explícitas en lugar de memorizar el código país.

---

## 7. Modelos que se benefician más

### 7.1 Predicción sobre cada familia

| Modelo | Sin nuevas features (R² test) | Con W1+W2 (R² esperado) | Ganancia esperada |
|---|:--:|:--:|:--:|
| Naive | 0,437 | 0,437 | 0 (no usa features) |
| **Ridge** | 0,541 | **0,72-0,76** | **+0,18-0,22** |
| Random Forest | 0,720 | 0,78-0,82 | +0,06-0,10 |
| MLP | 0,526 | 0,68-0,75 | +0,15-0,22 |
| Gradient Boosting (nuevo) | n/d | 0,80-0,85 | n/d |

La hipótesis fuerte es que **Ridge se beneficiará más en
términos relativos**: pasaría de ser el más débil de los tres
modelos paramétricos a competir directamente con RF. Esto
ocurriría porque las features macroeconómicas dan a Ridge la
información que RF antes inferia mediante interacciones de las
features identitarias. Es un resultado interesante para la
memoria: demostraría que **gran parte del gap entre Ridge y RF
no era debido a las no linealidades, sino a la ausencia de
información**.

### 7.2 Modelos nuevos que conviene incorporar

- **Gradient Boosting (XGBoost / LightGBM)**: con un espacio de
  features mucho más rico, esta familia debería superar a
  Random Forest. Es práctica estándar en problemas tabulares
  reales y no se ha probado todavía en el pipeline.
- **CatBoost**: maneja nativamente categóricas y missings, y
  funciona bien sin tanto preprocesado. Útil como benchmark
  rápido.
- **MLP con embeddings entrenables**: con embeddings para `geo`
  y `country_code` y normalización por lotes en cada capa, el
  MLP debería al menos igualar a RF. Si tras añadir las features
  el MLP sigue perdiendo, replicaría definitivamente el
  resultado Grinsztajn et al. (2022) en contexto socioeconómico
  real.
- **Modelos especializados en series temporales por panel**:
  un *Panel Fixed Effects* clásico de econometría como
  comparativa de referencia, y opcionalmente un Temporal Fusion
  Transformer si el horizonte se extiende.

---

## 8. Diseño experimental: cómo demostrar que las features ayudan

### 8.1 Protocolo de validación

La validación temporal estricta actual (TRAIN 2016-2022, VAL
2023, TEST 2024-2025) se mantiene. Adicionalmente, se
introducen dos refinamientos:

**Rolling-origin evaluation.** En lugar de un único split, se
evalúan cinco horizontes consecutivos:

| Fold | TRAIN | VAL | TEST |
|---|---|---|---|
| F1 | 2016-2020 | 2021 | 2022 |
| F2 | 2016-2021 | 2022 | 2023 |
| F3 | 2016-2022 | 2023 | 2024 |
| F4 | 2016-2023 | 2024 | 2025 |
| F5 | 2016-2024 | 2025 | (hold-out) |

Esto convierte la comparativa en cinco mediciones independientes
y permite reportar **intervalos de confianza sobre las métricas**,
no sólo un valor puntual. Es el método estándar en la literatura
de forecasting.

**Group-aware splitting para Tier A.** Como las features país
se replican entre regiones del mismo país, conviene reportar
adicionalmente métricas bajo `GroupKFold(group=country)` para
estimar la generalización a países no vistos durante el
entrenamiento.

### 8.2 Diseño de ablación

La pregunta científica es: *¿qué oleada de features aporta
ganancia significativa?* Se diseña una **batería de modelos
encadenada** sobre el mismo modelo base (Random Forest, mismos
hiperparámetros congelados):

| Configuración | Features | Hipótesis |
|---|---|---|
| M0 | Baseline actual (14 features) | Reproducir 0,720 |
| M1 | M0 + W1 (emp_rate lag, unemp_general lag) | +0,04 |
| M2 | M1 + W2 (PIB, inflación) | +0,03 sobre M1 |
| M3 | M2 + W3 (precariedad) | +0,02 sobre M2 |
| M4 | M3 + W4 (demografía y educación) | +0,01 sobre M3 |
| M5 | M4 sin `country_code` | Confirma que las features han substituido al país |
| M6 | M4 con leakage (sin lag) | Cota superior teórica de overfit |

Se reportan para cada configuración: MAE, RMSE, R², bias,
calibración (gráfico de predicción vs real), permutation
importance, distribución del error por país y por cohorte.

### 8.3 Significancia estadística

Para cada par de modelos consecutivos (Mn vs Mn+1), un test
de Diebold-Mariano modificado sobre los errores absolutos en
test contrasta si la diferencia es estadísticamente
significativa. Esto evita celebrar mejoras de 0,003 pp que son
ruido.

### 8.4 Sanity checks contra leakage

Dos comprobaciones imprescindibles:

- **Test de shuffle del target**: entrenar con `y` permutado
  aleatoriamente. Si las nuevas features siguen permitiendo
  R² > 0, hay un problema serio en la pipeline.
- **Test de futuro inaccesible**: para el split TEST 2024-2025,
  comprobar que ninguna feature usada en la predicción incluye
  observaciones de años ≥ 2024. Particularmente crítico para
  las features con lag 0 y 1.

### 8.5 Interpretabilidad

Para la nueva mejor configuración, calcular:

- **Permutation importance** (interpretabilidad robusta a
  cardinalidad).
- **SHAP values** sobre Gradient Boosting (descomposición local
  por predicción).
- **Partial Dependence Plots** sobre las features
  macroeconómicas para visualizar la forma funcional aprendida
  (¿es lineal? ¿hay umbrales?).

Estos resultados son el aporte de interpretación a la memoria.
Una hipótesis interesante: la dependencia parcial de la tasa
sobre el PIB debería mostrar **un cambio de régimen** en torno
a la crisis COVID. Si el modelo lo recoge, es un resultado
publicable.

---

## 9. Recomendaciones finales y próximos pasos

**Recomendación operativa principal:** ejecutar la oleada W1
(`yth_empl_030` + `lfst_r_lfu3rt`) como prueba rápida antes de
cualquier descarga adicional. Los datos están en local, la
implementación es de un día, y permite calibrar empíricamente
si el supuesto teórico — Ridge converge a RF al inyectar la
señal macroeconómica — se cumple en los datos del TFM. Si se
confirma, justifica el resto del trabajo. Si no se cumple,
revela algo interesante sobre la naturaleza del problema y
obliga a replantear las oleadas siguientes.

**Recomendación metodológica:** mantener `yth_empl_110` como
*single source of truth* para el target. Todas las nuevas
features se mergean por `(geo, sex, age, year)` o se
*broadcast* desde país cuando proceda. Los lags se aplican
después del merge, no antes.

**Recomendación de presentación en la memoria:** los resultados
de esta fase pueden estructurarse como un **capítulo nuevo de
extensión y trabajo futuro**, o reemplazar la sección 8.3 del
estudio comparativo actual. La opción primera tiene la ventaja
de preservar la limpieza expositiva del estudio inicial; la
segunda integra el trabajo en un único flujo. La decisión
depende del nivel de detalle que el director del TFM espere.

**Próximo entregable concreto:** un script
`extend_dataset.py` que ejecute W1 sobre `yth_empl_110` y
produzca `yth_empl_110_extended_w1.parquet`, reutilizando el
pipeline de ETL ya existente. Sobre ese parquet se relanzan los
cuatro modelos del estudio comparativo y se reporta la tabla
M0 → M1 de la sección 8.2. Tiempo estimado: dos sesiones de
trabajo.
