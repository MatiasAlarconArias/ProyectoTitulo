# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO XGBOOST SEMI-SUPERVISADO (Versión Avanzada con Optuna)
# ==========================================

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import QuantileTransformer
import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA Y DEFINICIÓN DE VARIABLES
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

features = ["SiO2", "Na2O", "K2O"]
target = "Li_icpms"
id_col = "Sample"

df = df.dropna(subset=features, how='any')

df_labeled = df[df[target].notnull()]
df_unlabeled = df[df[target].isnull()]

X_labeled = df_labeled[features].copy()
y_labeled = df_labeled[target].copy()
X_unlabeled = df_unlabeled[features].copy()

# ==========================================
# ➕ CREACIÓN DE VARIABLES DE INTERACCIÓN
# ==========================================
print("\n====================================")
print("➕ CREACIÓN DE VARIABLES DE INTERACCIÓN (potencias y log)")
print("====================================")

def add_interactions(df_temp):
    df_temp["SiO2_Na2O"] = df_temp["SiO2"] * df_temp["Na2O"]
    df_temp["Na2O_K2O"] = df_temp["Na2O"] * df_temp["K2O"]
    df_temp["SiO2_K2O"] = df_temp["SiO2"] * df_temp["K2O"]
    df_temp["Na2O_sq"] = df_temp["Na2O"] ** 2
    df_temp["K2O_log"] = np.log1p(df_temp["K2O"])
    df_temp["SiO2_log"] = np.log1p(df_temp["SiO2"])
    return df_temp

X_labeled = add_interactions(X_labeled)
X_unlabeled = add_interactions(X_unlabeled)

features = X_labeled.columns.tolist()
print(f"✅ Variables finales utilizadas: {features}")

# ==========================================
# ⚖️ NORMALIZACIÓN (QuantileTransformer)
# ==========================================
print("\n====================================")
print("⚖️ NORMALIZACIÓN DE VARIABLES GEOQUÍMICAS")
print("====================================")

scaler = QuantileTransformer(output_distribution="normal", random_state=42)
X_labeled = pd.DataFrame(scaler.fit_transform(X_labeled), columns=features, index=X_labeled.index)
X_unlabeled = pd.DataFrame(scaler.transform(X_unlabeled), columns=features, index=X_unlabeled.index)
print("✅ Normalización completada con QuantileTransformer (distribución normal).")

# ==========================================
# 🧠 OPTUNA: BÚSQUEDA DE HIPERPARÁMETROS
# ==========================================
print("\n====================================")
print("🧠 OPTIMIZACIÓN DE HIPERPARÁMETROS CON OPTUNA")
print("====================================")

def objective(trial):
    params = {
        "objective": "reg:squarederror",
        "n_estimators": trial.suggest_int("n_estimators", 1000, 2500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05),
        "max_depth": trial.suggest_int("max_depth", 5, 9),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 0.4),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 3.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
        "n_jobs": -1,
        "random_state": 42,
    }

    model = XGBRegressor(**params)
    kf = RepeatedKFold(n_splits=5, n_repeats=2, random_state=42)
    rmse_scores = []

    for train_idx, val_idx in kf.split(X_labeled):
        X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
        y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))

    return np.mean(rmse_scores)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=30)
best_params = study.best_params
print("\n✅ Mejores hiperparámetros encontrados:")
for k, v in best_params.items():
    print(f"   {k}: {v}")

# ==========================================
# 🚀 FASE 1: ENTRENAMIENTO SUPERVISADO
# ==========================================
print("\n====================================")
print("🚀 FASE 1: ENTRENAMIENTO SUPERVISADO (Repeated K-Fold)")
print("====================================")

model = XGBRegressor(**best_params)
kf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
rmse_scores, r2_scores = [], []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_labeled)):
    X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
    y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))
    r2_scores.append(r2_score(y_val, y_pred))
    print(f"   📂 Fold {fold+1}: RMSE = {rmse_scores[-1]:.4f}, R² = {r2_scores[-1]:.4f}")

mean_rmse, mean_r2 = np.mean(rmse_scores), np.mean(r2_scores)
print(f"\n✅ RMSE promedio: {mean_rmse:.4f}")
print(f"✅ R² promedio: {mean_r2:.4f}")

# ==========================================
# 🔁 FASE 2: SEMI-SUPERVISADO (igual estructura)
# ==========================================
print("\n====================================")
print("🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO OPTIMIZADO")
print("====================================")

base_model = model
max_iterations = 20
threshold = 0.15

for iteration in range(max_iterations):
    print(f"\n🔄 Iteración {iteration + 1}")
    base_model.fit(X_labeled, y_labeled)
    preds = base_model.predict(X_unlabeled)

    # Se eligen las muestras con menor error relativo
    errors = np.abs(preds - np.mean(preds))
    conf_mask = errors < np.percentile(errors, 25)

    confident_samples = X_unlabeled[conf_mask]
    confident_targets = preds[conf_mask]

    if len(confident_samples) == 0:
        print("❌ No hay predicciones suficientemente confiables. Fin de iteraciones.")
        break

    print(f"✅ {len(confident_samples)} nuevas muestras añadidas (threshold dinámico)")

    X_labeled = pd.concat([X_labeled, confident_samples])
    y_labeled = pd.concat([y_labeled, pd.Series(confident_targets, index=confident_samples.index)])
    X_unlabeled = X_unlabeled.drop(index=confident_samples.index)

print("\n🏁 Proceso semi-supervisado completado.")
print(f"Total de muestras finales: {len(X_labeled)}")

print("\n📦 Conteo de muestras:")
print(f"   🔹 Muestras etiquetadas originales: {len(df_labeled)}")
print(f"   🔹 Muestras sin etiqueta originales: {len(df_unlabeled)}")
print(f"   🔹 Muestras etiquetadas finales: {len(X_labeled)}")
print(f"   🔹 Muestras aún sin etiqueta: {len(X_unlabeled)}")

# ==========================================
# 📈 EVALUACIÓN FINAL
# ==========================================
print("\n====================================")
print("📈 EVALUACIÓN FINAL POST FASE 2")
print("====================================")

rmse_scores_2, r2_scores_2 = [], []
for train_idx, val_idx in kf.split(X_labeled):
    X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
    y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]
    base_model.fit(X_train, y_train)
    y_pred = base_model.predict(X_val)
    rmse_scores_2.append(np.sqrt(mean_squared_error(y_val, y_pred)))
    r2_scores_2.append(r2_score(y_val, y_pred))

print(f"\n✅ RMSE promedio (Fase 2): {np.mean(rmse_scores_2):.4f}")
print(f"✅ R² promedio (Fase 2): {np.mean(r2_scores_2):.4f}")

# ==========================================
# 📊 COMPARACIÓN DIRECTA ENTRE FASE 1 Y FASE 2
# ==========================================
print("\n📊 Comparación Fase 1 vs Fase 2:")
print(f"   RMSE inicial (F1): {mean_rmse:.4f} → final (F2): {np.mean(rmse_scores_2):.4f}")
print(f"   R² inicial   (F1): {mean_r2:.4f} → final (F2): {np.mean(r2_scores_2):.4f}")


# ==========================================
# 🔮 PREDICCIONES FINALES Y EXPORTACIÓN (sobre datos originales sin etiqueta)
# ==========================================
print("\n====================================")
print("🔮 PREDICCIONES FINALES SOBRE MUESTRAS ORIGINALES SIN ETIQUETA")
print("====================================")

# Guardamos copia de los features originales antes de crear interacciones
features_original = ["SiO2", "Na2O", "K2O"]

# Entrenamos el modelo final con todas las muestras etiquetadas resultantes
base_model.fit(X_labeled, y_labeled)

# Aplicamos mismas transformaciones a las muestras originalmente sin etiqueta
X_unlabeled_original = df_unlabeled[features_original].copy()
X_unlabeled_original = add_interactions(X_unlabeled_original)
X_unlabeled_original = pd.DataFrame(
    scaler.transform(X_unlabeled_original),
    columns=X_unlabeled_original.columns,
    index=X_unlabeled_original.index
)

# Generamos predicciones finales
final_preds = base_model.predict(X_unlabeled_original)

# Construimos el DataFrame con Sample + predicción + variables
resultados = df_unlabeled[[id_col] + features_original].copy()
resultados["Prediccion_Li_icpms"] = final_preds

# Exportamos resultados
resultados.to_excel("predicciones_Li_icpms.xlsx", index=False)

print(f"\n✅ Archivo 'predicciones_Li_icpms.xlsx' generado correctamente.")
print(f"   Total de muestras originales sin etiqueta predichas: {len(resultados)}")

print("\n====================================")
print("✅ FLUJO COMPLETO FINALIZADO CON OPTUNA + REPEATED K-FOLD")
print("====================================")
