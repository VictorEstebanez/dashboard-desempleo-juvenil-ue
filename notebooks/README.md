# Notebooks

El análisis de este TFM está implementado como **scripts ejecutables y
reproducibles** en [`../src/`](../src/) en lugar de cuadernos Jupyter, para
garantizar la trazabilidad y la ejecución por línea de comandos (cada fase
escribe sus salidas en `data/`, `models/` y `reports/`).

Esta carpeta queda reservada para cuadernos exploratorios complementarios. Si
deseas explorar el dataset de forma interactiva, puedes cargar los datos
procesados, por ejemplo:

```python
import pandas as pd
df = pd.read_parquet("../data/processed/yth_empl_110_modelable.parquet")
df.head()
```
