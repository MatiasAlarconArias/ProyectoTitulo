# Predicción de litio y tierras raras en muestras de roca

Proyecto de título de Ingeniería Civil Informática. El estudio evalúa qué tan bien se pueden estimar la concentración de litio y la suma de elementos de tierras raras (REE) a partir de la composición química y la ubicación de una muestra de roca.

El objetivo es apoyar la exploración temprana y orientar la selección de muestras para análisis posteriores. Cada predicción corresponde a una muestra con mediciones geoquímicas. Las coordenadas por sí solas son insuficientes para ejecutar los modelos.

## Modelos y variables

| Estudio | Variable objetivo | Escala de entrenamiento | Modelo que se exporta |
| --- | --- | --- | --- |
| [Litio](Prediccion_litio/) | `Li_icpms` | Original | Random Forest |
| [Tierras raras](Tierras_raras/) | `sum_ree` | Logaritmo en base 10 | XGBoost |

El repositorio también incluye experimentos con regresión de vectores de soporte (SVR), TabNet y GPT para datos tabulares.

## Metodología

Los scripts de Random Forest siguen cuatro etapas.

1. **Preparación de las muestras.** Convierten los valores bajo el límite de detección, por ejemplo, `<10` pasa a `5`. Cuando existe la columna `SUM (no water)`, conservan las muestras con un balance de óxidos entre 94 y 102.
2. **Selección de variables.** Combinan óxidos mayores, elementos traza y coordenadas. Para tierras raras se calculan además indicadores como la suma de álcalis y la relación entre hierro y magnesio.
3. **Entrenamiento.** Aplican validación cruzada anidada con cinco particiones externas y cinco internas. Optuna prueba 100 configuraciones por partición externa para ajustar los hiperparámetros.
4. **Evaluación.** Calculan R² y RMSE y generan gráficos de valores observados frente a predicciones, importancia de variables, correlaciones y distribución espacial.

Las particiones son aleatorias. Para evaluar el desempeño en una zona geográfica nueva habría que reservar regiones completas durante la validación.

## Ejecución local

La base de datos original queda fuera de la versión de trabajo. Para entrenar los modelos se necesita un archivo autorizado llamado `base-de-datos.xlsx` en la raíz del repositorio, con una fila por muestra en la primera hoja.

Antes de ejecutar, comprueba los nombres de las columnas en los scripts de [litio](Prediccion_litio/Modelo_litio.RF.py) y [tierras raras](Tierras_raras/Modelo_Ree_RF.py). Ambos utilizan campos como `SiO2`, `Al2O3`, `Longitude (X)` y `Latitude (Y)`, además de la variable objetivo correspondiente.

### Preparar el entorno en Windows

Desde la raíz del repositorio, ejecuta en PowerShell los siguientes comandos para los ejemplos de Random Forest y la exportación de modelos.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "pandas>=2,<3" numpy openpyxl matplotlib "scikit-learn>=1.2" optuna xgboost joblib
```

### Entrenar y evaluar

Ejecuta el script del estudio que quieras reproducir. La búsqueda de hiperparámetros puede tardar varias horas según el equipo y el tamaño de la base.

```powershell
python Prediccion_litio/Modelo_litio.RF.py
python Tierras_raras/Modelo_Ree_RF.py
```

Cada script guarda las figuras en la carpeta `graficos` de su estudio. Revisa los mapas y resultados por muestra antes de compartirlos, ya que pueden revelar ubicaciones y mediciones originales.

### Exportar modelos

Los scripts de [obtener_modelos](obtener_modelos/) realizan su propio entrenamiento y guardan los modelos en formato Joblib.

| Comando | Archivo generado |
| --- | --- |
| `python obtener_modelos/guardar_Li.py` | `modelo_litio_rf.joblib` |
| `python obtener_modelos/guardar_ree.py` | `modelo_ree_xg.joblib` |
