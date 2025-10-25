# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO XGBOOST SEMI-SUPERVISADO (Optimizado)
# ==========================================

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import RobustScaler

# ==========================================
# 🧩 CARGA Y DEFINICIÓN DE VARIABLES
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

features = ["SiO2", "TiO2", "MgO", "CaO", "Na2O", "K2O"]
target = "Li_icpms"
id_col = "Sample"

df = df.dropna(subset=features, how='any')

df_labeled = df[df[target].notnull()]
df_unlabeled = df[df[target].isnull()]

X_labeled = df_labeled[features]
y_labeled = df_labeled[target]
X_unlabeled = df_unlabeled[features]

# Guardamos conteos iniciales
original_labeled_count = len(df_labeled)
original_unlabeled_count = len(df_unlabeled)

# ==========================================
# ⚖️ NORMALIZACIÓN
# ==========================================
print("\n====================================")
print("⚖️ NORMALIZACIÓN DE VARIABLES GEOQUÍMICAS")
print("====================================")

scaler = RobustScaler()
X_labeled = pd.DataFrame(scaler.fit_transform(X_labeled), columns=features, index=X_labeled.index)
X_unlabeled = pd.DataFrame(scaler.transform(X_unlabeled), columns=features, index=X_unlabeled.index)

print("✅ Normalización completada con RobustScaler.")

# ==========================================
# 🚀 FASE 1: ENTRENAMIENTO SUPERVISADO (K-FOLD)
# ==========================================
print("\n====================================")
print("🚀 FASE 1: ENTRENAMIENTO SUPERVISADO (K-FOLD)")
print("====================================")

model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.2,
    reg_alpha=0.5,
    reg_lambda=2.0,
    min_child_weight=3,
    n_jobs=-1,
    random_state=42
)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
rmse_scores, r2_scores = [], []

print("🔎 Ejecutando validación cruzada 5-Fold...")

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

mean_rmse, mean_r2 = np.mean(rmse_scores), np.mean(r2_scores)
print(f"\n✅ RMSE promedio: {mean_rmse:.4f}")
print(f"✅ R² promedio: {mean_r2:.4f}")

model.fit(X_labeled, y_labeled)
base_model = model

# ==========================================
# 🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO OPTIMIZADO
# ==========================================
print("\n====================================")
print("🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO OPTIMIZADO")
print("====================================")

max_iterations = 20
threshold = 0.15  # valor inicial dinámico

for iteration in range(max_iterations):
    print(f"\n🔄 Iteración {iteration + 1}")
    base_model.fit(X_labeled, y_labeled)
    preds = base_model.predict(X_unlabeled)

    pred_std = np.std(preds)
    conf_mask = np.abs(preds - np.mean(preds)) < (threshold * pred_std)

    confident_samples = X_unlabeled[conf_mask]
    confident_targets = preds[conf_mask]

    if len(confident_samples) == 0:
        print("❌ No hay predicciones suficientemente confiables. Fin de iteraciones.")
        break

    print(f"✅ {len(confident_samples)} nuevas muestras añadidas (threshold={threshold:.3f})")

    X_labeled = pd.concat([X_labeled, confident_samples])
    y_labeled = pd.concat([y_labeled, pd.Series(confident_targets, index=confident_samples.index)])
    X_unlabeled = X_unlabeled.drop(index=confident_samples.index)

    # 🔽 Decremento dinámico del threshold
    threshold = max(0.03, threshold - 0.005)

print("\n🏁 Proceso semi-supervisado completado.")
print(f"Total de muestras finales: {len(X_labeled)}")

# ==========================================
# 📈 EVALUACIÓN FINAL
# ==========================================
print("\n====================================")
print("📈 EVALUACIÓN POSTERIOR A LA FASE 2")
print("====================================")

rmse_scores_2, r2_scores_2 = [], []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_labeled)):
    X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
    y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]

    base_model.fit(X_train, y_train)
    y_pred = base_model.predict(X_val)

    rmse_scores_2.append(np.sqrt(mean_squared_error(y_val, y_pred)))
    r2_scores_2.append(r2_score(y_val, y_pred))

mean_rmse_2, mean_r2_2 = np.mean(rmse_scores_2), np.mean(r2_scores_2)
print(f"\n✅ RMSE promedio (Fase 2): {mean_rmse_2:.4f}")
print(f"✅ R² promedio (Fase 2): {mean_r2_2:.4f}")

print("\n📊 Comparación Fase 1 vs Fase 2:")
print(f"   RMSE inicial: {mean_rmse:.4f} → final: {mean_rmse_2:.4f}")
print(f"   R² inicial:   {mean_r2:.4f} → final: {mean_r2_2:.4f}")

# ==========================================
# 🔮 PREDICCIONES FINALES Y EXPORTACIÓN
# ==========================================
print("\n====================================")
print("🔮 PREDICCIONES FINALES")
print("====================================")

if not X_unlabeled.empty:
    final_preds = base_model.predict(X_unlabeled)

    print("\n📊 Estadísticas de las predicciones finales:")
    print(f"Media: {np.mean(final_preds):.4f}")
    print(f"Desviación estándar: {np.std(final_preds):.4f}")
    print(f"Mínimo: {np.min(final_preds):.4f}")
    print(f"Máximo: {np.max(final_preds):.4f}")

    # 🔹 Nuevo bloque de conteo de muestras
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
