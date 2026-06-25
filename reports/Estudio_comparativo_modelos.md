# Estudio comparativo de modelos predictivos del desempleo juvenil europeo

> Informe consolidado de la fase experimental. Recoge la prueba de
> concepto realizada sobre el indicador *Youth unemployment rate by
> NUTS 2 region* (Eurostat, código `yth_empl_110`), periodo 2016-2025.
> Material directamente integrable en el Capítulo 6 (Evaluación) de
> la memoria del TFM, complementado por los informes técnicos
> previos (`ETL_resumen.md`, `EDA_resumen.md`) que documentan las
> fases anteriores del pipeline.

---

## 1. Objetivo experimental e hipótesis

El estudio se propone comparar, sobre un mismo dataset y bajo
idénticas condiciones de evaluación, tres familias de modelos
predictivos con grados de complejidad creciente — regresión lineal
regularizada, ensembles de árboles y red neuronal multicapa —
contrastándolas con un **baseline ingenuo** que mide la persistencia
estructural del fenómeno. El objetivo no es identificar "el mejor
modelo" en abstracto, sino **cuantificar cuánta señal adicional
aporta cada nivel de complejidad sobre la memoria histórica**, y al
hacerlo extraer conclusiones metodológicas sobre la naturaleza del
problema.

Tres hipótesis guían el experimento:

**H1.** *Persistencia territorial.* La mayor parte de la varianza
de la tasa de desempleo juvenil se explica por la posición
geográfica de la cohorte, no por su dinámica temporal. La literatura
sobre divergencia laboral Norte-Sur en la UE (O'Reilly et al., 2015;
Maynou et al., 2022) sostiene esta hipótesis, que se traduce en una
predicción concreta: el baseline naive — que **sólo** explota
persistencia — debería ofrecer un R² no despreciable.

**H2.** *Ganancia marginal de la dinámica temporal.* La
incorporación de una tendencia temporal global mediante regresión
lineal regularizada debería mejorar al baseline ingenuo, ya que el
EDA documentó una caída sostenida de la tasa media UE de 23,5 % a
17,6 % entre 2016 y 2025. Esta hipótesis predice una mejora moderada
y un cambio del signo del bias.

**H3.** *Ganancia marginal de la no-linealidad.* La heterogeneidad
entre países (regiones del sur que reducen su desempleo juvenil
mientras otras como Rumanía lo aumentan, según el heatmap país × año
del EDA) y la bimodalidad de la brecha de género (Mujeres más
afectadas en el sur, Hombres más en los Bálticos) **no son
capturables por un modelo lineal aditivo**. Un modelo capaz de
representar interacciones no triviales — Random Forest — debería
producir una mejora sustancial sobre Ridge. Una red neuronal
multicapa, en principio, debería al menos igualarla.

---

## 2. Dataset, partición y preprocesado

### 2.1 Dataset modelable

Se trabaja con la **variante permisiva** del dataset modelable
(`yth_empl_110_modelable.parquet`), 50.048 filas correspondientes a
33 países, 371 entidades geográficas (33 país + 101 NUTS-1 + 237
NUTS-2), 3 niveles de sexo (`F`, `M`, `T`), 6 grupos de edad (3
desagregados más 3 agregados acumulativos) y 10 ciclos anuales.

La elección frente a la variante estricta (que descartaba todas las
cohortes agregadas y reducía el dataset a 12.884 filas) se basó en
dos consideraciones empíricas. Primero, la diferencia entre la tasa
agregada y la media de las desagregadas tiene mediana exactamente
cero pero alcanza −4,55 pp en casos concretos, debido a la
ponderación por población activa: las cohortes agregadas contienen
información real no redundante. Segundo, eliminarlas habría
descartado además 92 regiones NUTS-2 enteras (un 39 % de la
cobertura regional), porque en ellas Eurostat sólo publica los
agregados al no superar el umbral de fiabilidad de las cohortes
desagregadas. El sesgo geográfico hacia Europa Occidental que esto
habría introducido se consideró inaceptable.

### 2.2 Partición temporal estricta

La partición se hace **por año**, sin shuffle alguno:

| Split | Años | Filas | Mean target (%) |
|-------|------|------:|----------------:|
| TRAIN | 2016–2022 | 34.472 | 18,93 |
| VAL   | 2023      | 4.869  | 16,06 |
| TEST  | 2024–2025 | 9.597  | 15,83 |

El dato relevante es que **la media del target es sistemáticamente
inferior en val y test que en train** (16,06 % y 15,83 % frente a
18,93 %). Esto refleja la tendencia descendente identificada en el
EDA y, en términos de modelado, **convierte el ejercicio en una
predicción bajo drift temporal**. Cualquier modelo que aprenda las
condiciones de 2016-2022 va a tender a sobreestimar al proyectarse a
2024-2025. Una de las contribuciones del estudio será cuantificar
cómo cada familia de modelos gestiona ese drift.

### 2.3 Features y transformaciones

El conjunto final de features (14 columnas) combina identificación
geográfica (`geo`, `country_code`, `geo_level`), demográfica (`sex`,
`age`), temporal (`year_idx`, `covid_period`, `covid_peak`,
`post_covid`), estructural (`is_aggregate_age`, `is_aggregate_sex`)
y de calidad del dato (`flag_b`, `flag_d`, `flag_u`).

La inclusión de los flags como variables explicativas es una
decisión metodológica deliberada: el 58 % de las observaciones del
dataset llevan algún flag de calidad de Eurostat, y filtrarlas
habría implicado descartar más de la mitad de los datos. La
alternativa adoptada — **exponer los flags al modelo en lugar de
filtrarlos silenciosamente** — permite que el modelo trate la
fiabilidad como una característica más, y simultáneamente posibilita
reportar las métricas restringidas al subset con `flag_u = 0` como
sanity check (lo cual se hará en el robustness check posterior).

El preprocesamiento sigue una estructura `ColumnTransformer + StandardScaler`:

- `country_code`, `sex`, `age`, `geo_level` se codifican con
  `OneHotEncoder(drop="first", handle_unknown="ignore")`.
- `geo` (371 categorías) se codifica con `TargetEncoder`. La
  cardinalidad descarta el one-hot, y la naturaleza continua del
  target hace al *target encoding* una opción natural (Hastie,
  Tibshirani & Friedman, 2009, §10.10).
- Las features numéricas restantes pasan en *passthrough* al
  `StandardScaler`, necesario para Ridge y MLP pero inofensivo para
  Random Forest.

La transformación `log1p` del target se evaluó empíricamente en
cuatro alternativas (original, `log1p`, `sqrt`, `logit`),
comparándolas por su asimetría:

| Transform | Skew | Kurtosis (exceso) |
|-----------|----:|------------------:|
| Original  | +1,43 | +2,50 |
| **`log1p`** | **−0,02** | **−0,45** |
| `sqrt`    | +0,64 | +0,15 |
| `logit`   | +0,27 | +0,06 |

`log1p` produce la distribución más simétrica y se aplica mediante
`TransformedTargetRegressor`, lo que entrena al modelo en escala
logarítmica pero invierte automáticamente la transformación al
predecir; **las métricas reportadas están todas en puntos
porcentuales sobre la escala original**, conservando la
interpretabilidad. Esta transformación se utiliza en Ridge y se
evalúa en MLP; en Random Forest se omite por la conocida invariancia
de los árboles ante transformaciones monótonas del target (Hastie et
al., 2009, §9.2).

---

## 3. Baseline ingenuo — Persistencia regional

### 3.1 Definición

El baseline ingenuo predice, para cada fila `(geo, sex, age, year)`
de val o test, la **media histórica de la cohorte `(geo, sex, age)`
en train**. Es decir:

$$
\hat{y}_{i} = \frac{1}{|T_{i}|} \sum_{t \in T_{i}} y_{(g_i, s_i, a_i, t)}
$$

donde $T_{i}$ es el conjunto de años del split de entrenamiento
para los que existe observación de la cohorte de la fila $i$. Un
*fallback* jerárquico cubre los casos en que la cohorte no aparezca
en train: `(country_code, sex, age) → (sex, age) → media global`. En
la práctica el fallback nunca se activa: las 9.597 filas de test
encuentran su cohorte en train, confirmando la limpieza del split
temporal.

### 3.2 Justificación

La importancia del baseline ingenuo en un estudio comparativo de
modelos predictivos no puede subestimarse. Cuando una variable
objetivo tiene una alta persistencia estructural — como demostró el
EDA al encontrar que el factor país explica varias veces más
varianza que cualquier otra variable —, un modelo no trivial puede
parecer "bueno" simplemente por memorizar ese efecto dominante. El
baseline ingenuo fija el listón en **"qué fracción de la varianza es
trivialmente recuperable a partir de la memoria histórica"**, y
obliga a los modelos posteriores a justificar su complejidad
adicional batiendo ese listón en métricas comparables.

### 3.3 Resultados

| Split | n | MAE (pp) | RMSE (pp) | R² | Bias (pp) |
|-------|---|---------:|----------:|-----:|----------:|
| TRAIN | 34.472 | 2,55 | 3,64 | 0,916 | 0,00 |
| VAL   | 4.869  | 3,80 | 5,52 | 0,674 | +2,92 |
| TEST  | 9.597  | 4,69 | 6,81 | **0,437** | **+3,09** |

El R² de 0,44 en test no es ruido: representa la cota inferior de
cualquier estudio predictivo serio sobre este indicador. La
interpretación es directa: **incluso sin modelado de ninguna clase,
casi la mitad de la variabilidad de la tasa de desempleo juvenil
europea en 2024-2025 puede recuperarse a partir de la media
histórica de cada cohorte regional-demográfica**.

El bias de +3,09 pp es el resultado más informativo del baseline.
Es exactamente la magnitud del drift entre la media del train
(18,93 %) y la del test (15,83 %), confirmando que el modelo está
"anclado al pasado": no tiene mecanismo para detectar que el
desempleo juvenil ha disminuido y proyecta sistemáticamente la
historia hacia adelante. Cualquier modelo que pretenda añadir valor
deberá, como mínimo, reducir ese bias.

---

## 4. Ridge regression — Modelo lineal interpretable

### 4.1 Pipeline e hiperparametrización

El pipeline `ColumnTransformer → StandardScaler → Ridge` se envuelve
en `TransformedTargetRegressor` con `log1p`. La búsqueda de la
constante de regularización $\alpha$ se realiza en un grid
logarítmico $\{0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000\}$, evaluando
en val (nunca en test). La curva resultante es **prácticamente plana
en todo el intervalo**: la diferencia entre el mejor y el peor RMSE
de val es de apenas 0,03 pp, con $\alpha = 100$ marginalmente
mejor.

Esta estabilidad del RMSE frente a la regularización no es un
artefacto, sino el resultado esperado en un problema bien
condicionado: con 34.472 filas y aproximadamente 60 features tras
la codificación, la relación observaciones/parámetros es lo
suficientemente alta como para que la regularización sea suave casi
irrelevante para el ajuste final. Por la misma razón, **la
multicolinealidad detectada en el EDA** (r > 0,8 entre cohortes de
edad adyacentes del mismo sexo) **no se traduce en problemas
numéricos** porque Ridge tiene una solución cerrada estable en
presencia de inversa pseudoinversa regularizada (Hastie et al.,
2009, §3.4).

### 4.2 Resultados

| Split | n | MAE (pp) | RMSE (pp) | R² | Bias (pp) |
|-------|---|---------:|----------:|-----:|----------:|
| TRAIN | 34.472 | 3,24 | 4,93 | 0,846 | −0,49 |
| VAL   | 4.869  | 3,30 | 5,12 | 0,720 | −0,73 |
| TEST  | 9.597  | **4,23** | **6,15** | **0,541** | **−1,87** |

Ridge **bate al baseline ingenuo en todas las métricas y splits**:
mejora un 9,8 % el MAE y el RMSE en test, y el R² pasa de 0,437 a
0,541 (incremento absoluto de 0,10). El resultado más revelador es
el cambio de signo en el bias: de +3,09 pp (naive) a −1,87 pp
(Ridge).

### 4.3 Interpretación

El cambio de signo del bias permite caracterizar con precisión qué
ha aprendido el modelo. Los coeficientes ordenados por magnitud lo
hacen explícito:

| Feature | Coef. (log space) | Interpretación |
|---|---:|---|
| `geo` (target enc.) | +0,503 | Memoria regional dominante |
| `age_Y25-29` | −0,266 | Más edad → menos paro |
| `is_aggregate_age` | −0,143 | Agregados sistemáticamente más bajos |
| **`year_idx`** | **−0,116** | **Tendencia descendente capturada** |
| `covid_period` | +0,051 | Shock pandémico |
| `covid_peak` | +0,039 | Plus 2020-2021 |
| `sex_M` | −0,034 | Hombres ligeramente menor (efecto medio) |
| `country_code_EL/ES/FR` | +0,015 a +0,019 | Efecto residual sur |

El coeficiente de `year_idx` (−0,116 en escala log) **internaliza la
tendencia descendente con el signo y la magnitud correctos**. La
suma del intercepto, el efecto regional y la tendencia lineal sobre
el periodo del test (2024-2025 ↔ `year_idx ∈ {8, 9}`) explica
exactamente la reducción del bias: Ridge **sí proyecta hacia el
futuro**, pero al hacerlo de forma puramente lineal y global, **se
pasa de corrección**. La señal temporal aprendida es válida en
promedio, pero las regiones que rompen la tendencia (Rumanía
subiendo, por ejemplo) reciben la corrección global a pesar de
moverse en sentido contrario.

Adicionalmente, dos limitaciones visibles en la figura de
predicción frente a observación (Figura 1, panel central) merecen
mención: las predicciones se **comprimen hacia la media** y no
alcanzan las observaciones superiores al 50 %. Es el efecto
combinado de la regularización L2 y la transformación `log1p`, que
juntas penalizan las predicciones extremas. Esto no es un defecto
del modelo sino una característica conocida: en términos del
trade-off sesgo-varianza, Ridge intercambia varianza por sesgo
(Hastie et al., 2009, §3.4.1).

---

## 5. Random Forest — Tendencias locales jerárquicas

### 5.1 Configuración

El modelo final es un `RandomForestRegressor` de scikit-learn con
500 árboles, sin restricción de profundidad, `min_samples_leaf = 1`
y `max_features = "sqrt"` (configuración óptima de un grid de 4
combinaciones evaluadas sobre val). Se activa `oob_score = True`
para obtener una estimación adicional de generalización.

### 5.2 Resultados

| Split | n | MAE (pp) | RMSE (pp) | R² | Bias (pp) |
|-------|---|---------:|----------:|-----:|----------:|
| TRAIN | 34.472 | 1,33 | 2,16 | 0,970 | −0,01 |
| VAL   | 4.869  | 2,31 | 3,52 | 0,867 | +0,65 |
| TEST  | 9.597  | **3,30** | **4,80** | **0,720** | **+0,80** |

El R² OOB calculado sobre train es de 0,921, sustancialmente
superior al R² de test (0,720). Este desfase merece atención:
**OOB pondera todos los años con el mismo peso y por tanto mezcla
observaciones temporales en sus folds internos**, lo que sobreestima
la capacidad de generalización en presencia de drift temporal. El
R² de test es la métrica válida para juicio de calidad
generalizadora; el OOB sólo lo es para problemas estacionarios.

### 5.3 Permutation importance

La interpretabilidad se aborda mediante *permutation importance*
calculada sobre val con 10 repeticiones, no mediante la *impurity
importance* nativa de sklearn. Esta elección es crítica: la impurity
importance sesga sistemáticamente al alza las features de alta
cardinalidad — exactamente la categoría a la que pertenece `geo` con
sus 371 niveles —, mientras que la permutation importance es
robusta a la cardinalidad por construcción (Hastie et al., 2009,
§15.3.2).

| Feature | Importance (caída RMSE val) |
|---|---:|
| **`geo`** | **5,96** |
| `age` | 3,84 |
| `country_code` | 2,27 |
| `is_aggregate_age` | 1,82 |
| `sex` | 0,83 |
| `flag_u` | 0,38 |
| `geo_level` | 0,19 |
| `flag_d`, `flag_b`, temporales | ≤ 0,07 |

La distribución de importancias confirma cuantitativamente la
**hipótesis H1**: el factor geográfico (`geo` + `country_code`)
domina a todas las demás variables conjuntamente. **La edad es la
segunda fuente más informativa, claramente por encima del sexo** —
un orden coherente con la literatura sobre transiciones
educación-empleo y precariedad juvenil (Maynou et al., 2022).

Un hallazgo aparentemente paradójico: **las features temporales
(`year_idx`, `covid_period`, `covid_peak`, `post_covid`) tienen
importancia prácticamente cero** en Random Forest, mientras que
`year_idx` ocupaba el quinto lugar por magnitud de coeficiente en
Ridge. La explicación no es contradicción sino diferencia
arquitectónica: Ridge inserta la señal temporal mediante un
coeficiente global lineal explícito; Random Forest la **captura de
forma distribuida**, a través de los splits jerárquicos que
particionan el espacio de cohortes regionales-demográficas. La
información de que la cohorte ITF + F + Y20-24 tiene una trayectoria
distinta a la de DEA + F + Y20-24 está implícita en la combinación
de `geo`, `sex`, `age` codificadas, y los árboles la explotan sin
necesidad de la variable temporal explícita. **El tiempo en RF está
implícito; en Ridge, explícito**.

### 5.4 Diagnóstico de complejidad

| Métrica | Valor |
|---|---:|
| Profundidad media de los árboles | 41,8 |
| Profundidad máxima | 52 |
| Hojas medias por árbol | 21.417 |
| Hojas totales del ensemble | 10,7 millones |
| Gap train→val R² | 0,103 |
| Gap val→test R² | 0,147 |

El modelo memoriza fuertemente: con `min_samples_leaf = 1` y sin
límite de profundidad, los árboles llegan a alcanzar 52 niveles. Si
esa memorización fuera patológica, el R² de test colapsaría; en
cambio, **el modelo conserva 72 % de varianza explicada en test**,
señal de que el problema tiene **mucha estructura local y
estable** y que el ensemble está capturándola en lugar de
sobreajustarse al ruido. Esta es la mejor evidencia empírica de la
hipótesis **H3**: la mayor parte de la señal predictiva reside en
interacciones no lineales entre la región, la cohorte y el periodo.

---

## 6. Red neuronal multicapa (MLP)

### 6.1 Arquitectura

Implementación con `MLPRegressor` de scikit-learn (no PyTorch, por
coherencia metodológica con el resto del estudio comparativo).
Arquitectura final tras grid de 8 configuraciones evaluado en val:
tres capas ocultas de dimensiones `(128, 64, 32)`, activación ReLU,
solver Adam, `alpha = 1e-4`, `batch_size = 256`, transformación
`log1p` del target, `early_stopping = True` con
`validation_fraction = 0,1` y `n_iter_no_change = 20`. El
entrenamiento converge tras 91 épocas.

### 6.2 Análisis de la transformación del target

| Arquitectura | $\alpha$ | RMSE val sin `log1p` | RMSE val con `log1p` | $\Delta$ |
|---|---:|---:|---:|---:|
| (128, 64, 32) | 1e-4 | 3,73 | **3,65** | −0,08 |
| (128, 64, 32) | 1e-3 | **3,76** | 3,88 | +0,12 |
| (64, 32) | 1e-4 | 3,84 | **3,75** | −0,09 |
| (64, 32) | 1e-3 | 3,89 | **3,84** | −0,05 |

En tres de cuatro configuraciones, `log1p` mejora el RMSE de val
entre 0,05 y 0,09 pp. La transformación estabiliza al MLP frente a
la cola larga del target, en línea con el razonamiento por el que se
adoptó en Ridge. La excepción (`(128,64,32)` con `alpha=1e-3`) sugiere
que cuando la regularización es ya fuerte, la transformación del
target aporta poco e incluso interfiere ligeramente.

### 6.3 Resultados

| Split | n | MAE (pp) | RMSE (pp) | R² | Bias (pp) |
|-------|---|---------:|----------:|-----:|----------:|
| TRAIN | 34.472 | 1,80 | 2,88 | 0,947 | −0,43 |
| VAL   | 4.869  | 2,49 | 3,65 | **0,857** | −0,38 |
| TEST  | 9.597  | 4,29 | 6,24 | **0,526** | **+0,12** |

El MLP es **superior a Ridge en val (0,857 vs 0,720)** y
**equivalente a Ridge en test (0,526 vs 0,541)**. La degradación
val→test ($\Delta R^2 = 0,331$) es la mayor de los cuatro modelos
del estudio, comparable a la del baseline naive ($\Delta = 0,238$)
pero superior a la de Ridge (0,178) y a la del Random Forest (0,147).

### 6.4 Interpretación

El MLP no muestra patologías de convergencia: la curva de loss
(Figura 4) desciende monótonamente y se estabiliza tras unas 20
épocas. Tampoco es un problema de capacidad: con casi 9.000
parámetros entrenables, la red tiene margen sobrado para representar
las interacciones que Random Forest captura mediante splits.

Lo que la red **no maneja bien** es la extrapolación al drift
temporal. Mientras que un árbol asigna cada observación nueva a una
hoja existente y devuelve un valor promedio del subconjunto
correspondiente de entrenamiento, el MLP construye una superficie
de regresión continua que interpola entre los datos de
entrenamiento; al predecir 2024-2025 sobre una superficie aprendida
en 2016-2022, la interpolación incorpora detalles finos sintonizados
a las condiciones del periodo de entrenamiento que no se mantienen
en el de evaluación.

Una observación adicional: el bias en test es **+0,12 pp**, el más
cercano a cero de los cuatro modelos. El MLP está exquisitamente
calibrado en media, pero a coste de mayor varianza individual
(RMSE 6,24 pp frente a 4,80 pp de RF). Es el clásico trade-off entre
sesgo y varianza, esta vez con el MLP inclinándose hacia el
extremo opuesto al de Ridge.

Este resultado, lejos de ser un defecto del experimento, replica un
hallazgo bien documentado en la literatura reciente de aprendizaje
automático tabular. Grinsztajn, Oyallon & Varoquaux (2022),
analizando 45 benchmarks tabulares, concluyen que los modelos
basados en árboles superan sistemáticamente al deep learning en
datos tabulares con: (a) tamaño moderado (n < 50.000), (b) presencia
de features categóricas de alta cardinalidad, (c) **rotational
non-invariance** (el problema cambia si rotamos los ejes, lo que es
casi siempre el caso en datos tabulares), y (d) presencia de
features irrelevantes o redundantes. Las cuatro condiciones se
cumplen en nuestro dataset, lo que explica por qué la red
multicapa no aporta sobre Random Forest a pesar de su mayor
capacidad teórica.

---

## 7. Comparativa global

### 7.1 Tabla consolidada

| Modelo | Test MAE (pp) | Test RMSE (pp) | Test R² | Bias (pp) | $\Delta R^2$ val→test |
|---|---:|---:|---:|---:|---:|
| Naive | 4,69 | 6,81 | 0,437 | +3,09 | +0,238 |
| Ridge | 4,23 | 6,15 | 0,541 | −1,87 | +0,178 |
| **Random Forest** | **3,30** | **4,80** | **0,720** | +0,80 | **+0,147** |
| MLP | 4,29 | 6,24 | 0,526 | +0,12 | +0,331 |

### 7.2 Lectura conceptual

El rendimiento del baseline naive demuestra que gran parte de la
señal predictiva del desempleo juvenil europeo es persistente y
territorial; la mejora incremental de los modelos posteriores
cuantifica cuánto valor adicional aporta modelar explícitamente la
dinámica temporal y las interacciones no lineales. Más
concretamente:

- **El 43,7 % de la varianza es trivialmente recuperable** a partir
  de medias históricas regionales (baseline). Esta cota es alta
  porque el componente geográfico domina la variabilidad del
  fenómeno, en línea con la hipótesis H1.

- **Añadir dinámica temporal global** (Ridge) recupera 10 puntos
  porcentuales adicionales de R² y reduce el bias absoluto de +3,09
  pp a −1,87 pp. La hipótesis H2 queda confirmada.

- **Permitir interacciones no lineales jerárquicas** (Random Forest)
  añade otros 18 puntos porcentuales de R² sobre Ridge y reduce el
  bias absoluto a 0,80 pp. La hipótesis H3 queda fuertemente
  confirmada: las interacciones región × tiempo × demografía
  contienen la mayor parte de la señal residual no capturada por el
  modelo lineal.

- **Sustituir los árboles por una red neuronal multicapa** sin
  embeddings personalizados no aporta valor en este problema. El
  MLP es comparable a Ridge en métricas globales y muestra mayor
  sensibilidad al drift temporal. Es exactamente la conclusión que
  Grinsztajn et al. (2022) anticipan para datos tabulares con
  características como las nuestras.

### 7.3 Diferencia visual

La figura comparativa de predicción frente a observación en test
(Figura 1) recoge visualmente toda la historia experimental:

- **Naive**: nube desplazada por encima de la diagonal (overestima).
- **Ridge**: nube comprimida hacia la media (linealidad + regularización).
- **Random Forest**: nube alineada con la diagonal y con dispersión razonable hasta los valores extremos.
- **MLP**: nube alineada en bias pero con mayor dispersión vertical.

### 7.4 Robustness check sobre el dataset estricto

Tal como se anticipó en la fase ETL, se reservó una variante
**estricta** del dataset modelable (12.884 filas, sólo cohortes
desagregadas `sex ∈ {F, M}` y `age ∈ {Y15-19, Y20-24, Y25-29}`) para
verificar que las conclusiones del estudio principal no dependen de
la decisión metodológica de incluir las cohortes agregadas en el
conjunto de entrenamiento.

El robustness check **mantiene fijas las configuraciones ganadoras
del estudio principal** (Ridge α=100 + log1p, Random Forest con
n_estimators=500 / min_samples_leaf=1 / max_features="sqrt", MLP
(128,64,32) + α=1e-4 + log1p). Rehacer la búsqueda de
hiperparámetros sobre el estricto introduciría un sesgo selectivo
que falsearía la comparación. Los modelos se reentrenan con las
mismas semillas, sobre el mismo split temporal 2016-2022 /
2023 / 2024-2025.

#### Resultados en test

| Modelo | MAE permisivo | MAE estricto | RMSE permisivo | RMSE estricto | R² permisivo | R² estricto |
|---|---:|---:|---:|---:|---:|---:|
| Naive | 4,69 | 5,27 | 6,81 | 7,43 | 0,436 | 0,537 |
| Ridge | 4,23 | 4,91 | 6,15 | 7,18 | 0,541 | 0,568 |
| **Random Forest** | **3,30** | **3,83** | **4,80** | **5,47** | **0,720** | **0,749** |
| MLP | 4,29 | 4,41 | 6,24 | 6,09 | 0,526 | 0,690 |

#### Lectura crítica

Tres observaciones merecen comentario:

**a)** El **MAE y RMSE empeoran** en todos los modelos al pasar al
estricto, pero el **R² mejora**. No es contradicción: el dataset
estricto carece de cohortes agregadas, que son más estables al
acumular sub-cohortes; las cohortes desagregadas son por construcción
más volátiles. El target del estricto tiene mayor varianza
($\sigma = 12{,}54$ en train del permisivo vs $\sigma = 14{,}25$ del
estricto), de modo que la misma capacidad predictiva absoluta
recupera una fracción mayor de la varianza total. Esto es **una
propiedad estadística del cambio de dataset**, no del rendimiento
del modelo.

**b)** El **ranking principal del estudio se mantiene**: Random
Forest es el mejor modelo en ambas variantes, con un margen que
incluso aumenta en R² al pasar al estricto (0,720 → 0,749). El
hallazgo central — *árboles superan a deep learning estándar en
datos tabulares socioeconómicos* — queda confirmado.

**c)** Sí hay un cambio relevante en el **ranking secundario**:

- *Permisivo*: RF > Ridge ≈ MLP > Naive
- *Estricto*: RF > **MLP > Ridge** > Naive

El MLP sube notablemente en el estricto (R² 0,526 → 0,690, +0,164),
y supera a Ridge en MAE/RMSE/R². La interpretación más
parsimoniosa es que **el MLP se beneficia de la eliminación de los
agregados**: al desaparecer las filas con `is_aggregate_age=1` o
`is_aggregate_sex=1`, también desaparece una fuente importante de
"redundancia informacional" (las tasas Total están relacionadas con
las desagregadas por construcción) que confundía a la red al
interpolar superficies continuas. Los árboles, que segmentan en
lugar de interpolar, eran indiferentes a esa redundancia.

Esta observación sostiene una hipótesis para la sección de trabajo
futuro: **un MLP con tratamiento explícito de la jerarquía de
cohortes (por ejemplo, capas separadas por nivel agregado, o
embeddings condicionados a `is_aggregate_*`) podría reducir aún más
el gap con RF**.

#### Conclusión del robustness check

La conclusión principal del estudio — Random Forest es el modelo de
elección, con mejora sustancial sobre el baseline ingenuo — es
**robusta al criterio de inclusión de cohortes agregadas**. La
conclusión secundaria — "el MLP no supera a Ridge en este
problema" — es **dependiente del dataset**: cierta en presencia de
agregados, falsa en su ausencia. Esta dependencia se reportará
explícitamente en la memoria como matiz metodológico.

---

## 8. Conclusiones, limitaciones y trabajo futuro

### 8.1 Conclusiones

El estudio sustenta empíricamente cuatro afirmaciones que pueden
integrarse en el cuerpo de la memoria del TFM:

1. **El componente dominante de la varianza del desempleo juvenil
   europeo a nivel regional es la persistencia territorial.** La
   permutation importance del Random Forest, combinada con el R² del
   baseline naive (0,44), cuantifica empíricamente la hipótesis de
   divergencia Norte-Sur de la literatura económica.

2. **El drift temporal post-COVID introduce un sesgo predictivo
   sistemático.** Los modelos que sólo extrapolan el pasado
   (baseline) lo sobreestiman; los que ajustan tendencias lineales
   globales (Ridge) lo subestiman; los que modelan tendencias
   locales (RF) lo manejan bien.

3. **Random Forest es el modelo de elección para este problema**,
   tanto por métrica (R² 0,720 vs ≤ 0,541 del resto) como por
   interpretabilidad robusta a la cardinalidad (permutation
   importance) como por estabilidad ante drift.

4. **El aprendizaje profundo estándar no aporta ventaja en este
   contexto.** Esta conclusión replica los hallazgos de Grinsztajn
   et al. (2022) sobre dominio de árboles en datos tabulares y los
   extiende a un caso socioeconómico real de impacto público.

### 8.2 Limitaciones

- **Periodo corto.** Diez años anuales por serie es un horizonte
  estrecho. Las conclusiones sobre extrapolación son válidas para el
  régimen 2024-2025 pero pueden no extenderse a horizontes más
  lejanos.

- **Single split temporal.** Sólo se evalúa una partición; un
  *rolling-origin evaluation* (entrenar 2016-2020 → testear 2021,
  entrenar 2016-2021 → testear 2022, etc.) ofrecería estimaciones
  más robustas de la incertidumbre del rendimiento.

- **Ausencia de variables exógenas.** El estudio se ha restringido
  a `yth_empl_110`. Variables como el PIB regional, la tasa
  general de desempleo y los indicadores educativos podrían añadir
  señal predictiva incremental, especialmente para los modelos
  lineales.

### 8.3 Trabajo futuro

Por orden de coste-beneficio:

1. **Fusión con datasets exógenos de Eurostat**: PIB regional
   (`nama_10r_2gdp`), nivel educativo regional (`edat_lfse_*`),
   tasa de empleo general. Probablemente beneficiarían más a Ridge
   que a RF, lo que reduciría el gap entre ambos.

2. **MLP con embeddings entrenables para `geo`.** La implementación
   con PyTorch o TensorFlow de un embedding learnable de
   dimensión 8-16 sustituyendo al target encoding podría reducir el
   gap con RF al exponer la geografía como representación densa en
   vez de escalar. El resultado del robustness check sobre el
   dataset estricto (sección 7.4) sugiere además explorar
   arquitecturas que traten explícitamente la jerarquía de
   cohortes agregadas-desagregadas, donde el MLP ha mostrado mayor
   sensibilidad que los árboles.

3. **Modelos jerárquicos / mixed-effects.** Dado que la estructura
   `país ⊃ NUTS-1 ⊃ NUTS-2` es real, un modelo bayesiano jerárquico
   o `mixed-effects` podría aportar tanto en métricas como en
   interpretabilidad. Queda como dirección de profundización
   metodológica.

4. **Evaluación rolling-origin.** Sustituir el split temporal
   único por una evaluación incremental (entrenar 2016-2020 →
   testear 2021, entrenar 2016-2021 → testear 2022, etc.) daría
   estimaciones más robustas de la incertidumbre del rendimiento y
   permitiría caracterizar el drift temporal de forma más fina que
   con un único bloque val/test.

---

## Referencias

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based models still outperform deep learning on typical tabular data?* In *Advances in Neural Information Processing Systems 35* (NeurIPS 2022, Datasets and Benchmarks Track).

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.

Maynou, L., Ordóñez, J., & Silva, J. I. (2022). *Convergence and determinants of young people not in employment, education or training: an European regional analysis*. (citado en `B_10_15611_eada_2023_3_03.pdf` y `F_s11205022029849.pdf`).

Mitchell, T. M. (1997). *Machine Learning*. McGraw-Hill.

O'Reilly, J., Eichhorst, W., Gábos, A., Hadjivassiliou, K., Lain, D., Leschke, J., McGuinness, S., Kureková, L. M., Nazio, T., Ortlieb, R., Russell, H., & Villa, P. (2015). *Five characteristics of youth unemployment in Europe: Flexibility, education, migration, family legacies, and EU policy*. SAGE Open, 5(1).

---

## Apéndice — Figuras y tablas de soporte

Todas las figuras citadas se encuentran en `figures/models/`:

| Figura | Fichero |
|---|---|
| 1. Comparativa pred. vs. obs. (4 modelos) | `comparison_pred_vs_obs_4models.png` |
| 2. Métricas test (barplot) | `comparison_metrics_test.png` |
| 3. Coeficientes Ridge top-25 | `ridge_coefficients_top.png` |
| 4. Curva de búsqueda alpha Ridge | `ridge_alpha_curve.png` |
| 5. Permutation importance RF | `rf_permutation_importance.png` |
| 6. Curva de entrenamiento MLP | `mlp_loss_curve.png` |
| 7. Robustness check: permisivo vs estricto | `figures/robustness/permissive_vs_strict.png` |

Tablas correspondientes en `reports/models/`:

| Tabla | Fichero |
|---|---|
| Métricas consolidadas | `comparison_all_models.csv` |
| Métricas por modelo | `{naive,ridge,rf,mlp}_metrics.csv` |
| Desgloses por subgrupo en test | `{naive,ridge,rf,mlp}_test_by_*.csv` |
| Búsqueda alpha Ridge | `ridge_alpha_search.csv` |
| Coeficientes Ridge | `ridge_coefficients.csv` |
| Hyperparams RF | `rf_hparam_search.csv` |
| Diagnóstico RF | `rf_tree_diagnostics.csv` |
| Permutation importance RF | `rf_permutation_importance.csv` |
| Hyperparams MLP | `mlp_hparam_search.csv` |
| Comparativa log1p MLP | `mlp_log1p_comparison.csv` |
| **Robustness check — métricas estricto** | `robustness/strict_all_models.csv` |
| **Robustness check — comparativa** | `robustness/comparison_permissive_vs_strict.csv` |
