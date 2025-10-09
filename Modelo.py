# ==========================================
# 🔧 LIBRERÍAS
# ==========================================
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

# ==========================================
# 📂 CARGA DEL DATASET
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

# ==========================================
# 🔍 VARIABLES GEOQUÍMICAS Y OBJETIVO
# ==========================================
features = ["SiO2", "TiO2", "MgO", "CaO", "Na2O", "K2O"]
target = "Li_icpms"
id_col = "Sample"   # 👈 identificador de la muestra

# ==========================================
# 🧱 LIMPIEZA Y SEPARACIÓN DE DATOS
# ==========================================
df = df.dropna(subset=features, how='any')

df_labeled = df[df[target].notnull()]
df_unlabeled = df[df[target].isnull()]

X_labeled = df_labeled[features]
y_labeled = df_labeled[target]
X_unlabeled = df_unlabeled[features]

# ==========================================
# 🔁 ENTRENAMIENTO SEMI-SUPERVISADO ITERATIVO
# ==========================================
model = XGBRegressor(
    n_estimators=1000,       # 👈 muchos árboles para ajuste fino
    learning_rate=0.01,      # 👈 pasos pequeños = aprendizaje más preciso
    max_depth=8,             # 👈 árboles más profundos para relaciones complejas
    subsample=1.0,           # 👈 usa todo el dataset en cada árbol
    colsample_bytree=1.0,    # 👈 usa todas las variables en cada árbol
    gamma=0.1,               # 👈 regularización ligera para evitar sobreajuste
    reg_alpha=0.1,           # 👈 L1 regularization (penaliza complejidad)
    reg_lambda=1.0,          # 👈 L2 regularization (penaliza pesos grandes)
    min_child_weight=1,      # 👈 permite que los nodos dividan incluso con pocos datos
    n_jobs=-1,               # 👈 usa todos los núcleos del procesador
    random_state=42
)


max_iterations = 20     # permite que el modelo se refine varias veces
threshold = 0.10 

for iteration in range(max_iterations):
    print(f"\n==============================")
    print(f"🔄 Iteración semi-supervisada {iteration + 1}")
    print(f"==============================")

    # Entrenamos con los datos etiquetados actuales
    model.fit(X_labeled, y_labeled)

    # Predicciones sobre los datos sin etiqueta
    preds = model.predict(X_unlabeled)

    # Estimamos dispersión (incertidumbre)
    pred_std = np.std(preds)
    conf_mask = np.abs(preds - np.mean(preds)) < (threshold * pred_std)

    # Filtramos predicciones más confiables
    confident_samples = X_unlabeled[conf_mask]
    confident_targets = preds[conf_mask]

    if len(confident_samples) == 0:
        print("❌ No hay predicciones suficientemente confiables. Se detiene el proceso.")
        break

    print(f"✅ {len(confident_samples)} nuevas muestras añadidas al conjunto de entrenamiento.")

    # Añadimos al conjunto etiquetado
    X_labeled = pd.concat([X_labeled, confident_samples])
    y_labeled = pd.concat([y_labeled, pd.Series(confident_targets, index=confident_samples.index)])

    # Eliminamos las muestras usadas del conjunto no etiquetado
    X_unlabeled = X_unlabeled.drop(index=confident_samples.index)

print("\n==============================")
print("🏁 Entrenamiento semi-supervisado completado")
print("==============================")

# ==========================================
# 🔮 PREDICCIONES FINALES (con Sample)
# ==========================================
if not X_unlabeled.empty:
    final_preds = model.predict(X_unlabeled)

    print("\n🔮 Predicciones finales para valores faltantes en 'Li_icpms':")
    

    print("📊 Resumen estadístico de las predicciones:")
    print(f"Media: {np.mean(final_preds):.4f}")
    print(f"Desviación estándar: {np.std(final_preds):.4f}")
    print(f"Mínimo: {np.min(final_preds):.4f}")
    print(f"Máximo: {np.max(final_preds):.4f}")

    # ==========================================
    # 💾 GUARDAR PREDICCIONES EN NUEVO EXCEL
    # ==========================================
    resultados = []

    for i, (idx, row) in enumerate(X_unlabeled.iterrows()):
        resultados.append({
            "Sample": df_unlabeled.loc[idx, id_col],
            "Prediccion_Li_icpms": final_preds[i],
            "SiO2": row["SiO2"],
            "TiO2": row["TiO2"],
            "MgO": row["MgO"],
            "CaO": row["CaO"],
            "Na2O": row["Na2O"],
            "K2O": row["K2O"]
        })

    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_excel("predicciones_Li_icpms.xlsx", index=False)

    print(f"\n✅ Archivo 'predicciones_Li_icpms.xlsx' generado con {len(df_resultados)} muestras.")
else:
    print("\n✅ No quedaron valores faltantes sin predecir.")
