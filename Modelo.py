# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO XGBOOST SEMI-SUPERVISADO
# ==========================================
# Fase 1: Entrenamiento supervisado con validación cruzada K-Fold
# Fase 2: Predicción semi-supervisada iterativa y comparación de resultados
# ==========================================

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 🧩 CARGA Y DEFINICIÓN DE VARIABLES
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

features = ["SiO2", "TiO2", "MgO", "CaO", "Na2O", "K2O"]
target = "Li_icpms"
id_col = "Sample"

# Limpiamos registros sin datos geoquímicos
df = df.dropna(subset=features, how='any')

# Dividimos entre datos con y sin etiqueta
df_labeled = df[df[target].notnull()]
df_unlabeled = df[df[target].isnull()]

X_labeled = df_labeled[features]
y_labeled = df_labeled[target]
X_unlabeled = df_unlabeled[features]

# ==========================================
# 🚀 FASE 1: ENTRENAMIENTO SUPERVISADO CON VALIDACIÓN K-FOLD
# ==========================================
print("\n====================================")
print("🚀 FASE 1: ENTRENAMIENTO SUPERVISADO (K-FOLD)")
print("====================================")

# Configuración del modelo base
model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=8,
    subsample=1.0,
    colsample_bytree=1.0,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    min_child_weight=1,
    n_jobs=-1,
    random_state=42
)

# Validación cruzada con KFold
k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)

print(f"🔎 Ejecutando validación cruzada {k}-Fold...")

rmse_scores = []
r2_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_labeled)):
    X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
    y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    
    rmse_scores.append(rmse)
    r2_scores.append(r2)
    
    print(f"   📂 Fold {fold+1}: RMSE = {rmse:.4f}, R² = {r2:.4f}")

# Promedio de los resultados
mean_rmse = np.mean(rmse_scores)
mean_r2 = np.mean(r2_scores)

print("\n✅ Resultados promedio de validación cruzada:")
print(f"   🔹 RMSE promedio: {mean_rmse:.4f}")
print(f"   🔹 R² promedio: {mean_r2:.4f}")

# Entrenamiento final con todos los datos etiquetados.
model.fit(X_labeled, y_labeled)
base_model = model

# ==========================================
# 🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO ITERATIVO
# ==========================================
print("\n====================================")
print("🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO")
print("====================================")

max_iterations = 20
threshold = 0.10  # nivel de confianza (ajustable)

for iteration in range(max_iterations):
    print(f"\n------------------------------")
    print(f"🔄 Iteración {iteration + 1}")
    print(f"------------------------------")

    base_model.fit(X_labeled, y_labeled)
    preds = base_model.predict(X_unlabeled)

    # Estimamos incertidumbre (dispersión)
    pred_std = np.std(preds)
    conf_mask = np.abs(preds - np.mean(preds)) < (threshold * pred_std)

    # Filtramos predicciones más confiables
    confident_samples = X_unlabeled[conf_mask]
    confident_targets = preds[conf_mask]

    if len(confident_samples) == 0:
        print("❌ No hay predicciones suficientemente confiables. Fin de iteraciones.")
        break

    print(f"✅ {len(confident_samples)} nuevas muestras añadidas al conjunto de entrenamiento.")

    # Incorporamos las nuevas muestras al conjunto etiquetado
    X_labeled = pd.concat([X_labeled, confident_samples])
    y_labeled = pd.concat([y_labeled, pd.Series(confident_targets, index=confident_samples.index)])

    # Eliminamos las muestras ya usadas del conjunto sin etiqueta
    X_unlabeled = X_unlabeled.drop(index=confident_samples.index)

print("\n🏁 Proceso semi-supervisado completado.")
print(f"Total de muestras finales: {len(X_labeled)}")

# ==========================================
# 📊 EVALUACIÓN TRAS LA FASE SEMI-SUPERVISADA
# ==========================================
print("\n====================================")
print("📈 Evaluación posterior a la Fase 2 (Semi-Supervisada)")
print("====================================")

rmse_scores_2 = []
r2_scores_2 = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_labeled)):
    X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
    y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]
    
    base_model.fit(X_train, y_train)
    y_pred = base_model.predict(X_val)
    
    rmse = np.sqrt(mean_squared_error(y_val, y_pred))
    r2 = r2_score(y_val, y_pred)
    
    rmse_scores_2.append(rmse)
    r2_scores_2.append(r2)
    
    print(f"   📂 Fold {fold+1}: RMSE = {rmse:.4f}, R² = {r2:.4f}")

mean_rmse_2 = np.mean(rmse_scores_2)
mean_r2_2 = np.mean(r2_scores_2)

print("\n✅ Promedios después de la fase semi-supervisada:")
print(f"   🔹 RMSE promedio (Fase 2): {mean_rmse_2:.4f}")
print(f"   🔹 R² promedio (Fase 2): {mean_r2_2:.4f}")

# Comparación directa con la Fase 1
print("\n📊 Comparación Fase 1 vs Fase 2:")
print(f"   RMSE inicial (F1): {mean_rmse:.4f}  →  final (F2): {mean_rmse_2:.4f}")
print(f"   R² inicial   (F1): {mean_r2:.4f}  →  final (F2): {mean_r2_2:.4f}")

# ==========================================
# 🔮 PREDICCIONES FINALES Y EXPORTACIÓN
# ==========================================
print("\n====================================")
print("🔮 PREDICCIONES FINALES")
print("====================================")

original_labeled_count = len(df_labeled)
original_unlabeled_count = len(df_unlabeled)

if not X_unlabeled.empty:
    final_preds = base_model.predict(X_unlabeled)

    print("\n📊 Estadísticas de las predicciones finales:")
    print(f"Media: {np.mean(final_preds):.4f}")
    print(f"Desviación estándar: {np.std(final_preds):.4f}")
    print(f"Mínimo: {np.min(final_preds):.4f}")
    print(f"Máximo: {np.max(final_preds):.4f}")

    final_labeled_count = len(y_labeled)
    final_unlabeled_count = len(X_unlabeled)

    print("\n📦 Conteo de muestras:")
    print(f"   🔹 Muestras etiquetadas originales: {original_labeled_count}")
    print(f"   🔹 Muestras sin etiqueta originales: {original_unlabeled_count}")
    print(f"   🔹 Muestras etiquetadas finales: {final_labeled_count}")
    print(f"   🔹 Muestras aún sin etiqueta: {final_unlabeled_count}")

    resultados = []
    for i, (idx, row) in enumerate(X_unlabeled.iterrows()):
        resultados.append({
            "Sample": df_unlabeled.loc[idx, id_col],
            "Prediccion_Li_icpms": final_preds[i],
            **{f: row[f] for f in features}
        })

    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_excel("predicciones_Li_icpms.xlsx", index=False)
    print(f"\n✅ Archivo 'predicciones_Li_icpms.xlsx' generado con {len(df_resultados)} muestras.")
else:
    print("\n✅ No quedaron valores faltantes sin predecir.")

print("\n====================================")
print("📈 Flujo completo de fases finalizado.")
print("====================================")
