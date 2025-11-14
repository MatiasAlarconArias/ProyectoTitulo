# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO XGBOOST SEMI-SUPERVISADO
# ==========================================

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from xgboost import plot_importance
import matplotlib.pyplot as plt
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

features = ["SiO2", "TiO2", "MgO", "CaO", "Na2O", "K2O"]
target = "Li_icpms"
id_col = "Sample"

df = df.dropna(subset=features, how='any')

df_labeled = df[df[target].notnull()]
df_unlabeled = df[df[target].isnull()]

# ==========================================
# 🔒 RESERVAR 75 DATOS PARA VALIDACIÓN FINAL
# ==========================================
df_labeled_ordered = df_labeled.sample(frac=1, random_state=42)

df_val_reservado = df_labeled_ordered.iloc[:75]      # ← SOLO VALIDACIÓN FINAL
df_train_labeled = df_labeled_ordered.iloc[75:]      # ← ENTRENAMIENTO + SEMI-SUPERVISADO

# Datos para entrenamiento
X_labeled = df_train_labeled[features].copy()
y_labeled = df_train_labeled[target].copy()

# Datos reservados para evaluación final
X_labeled_orig = df_val_reservado[features].copy()
y_labeled_orig = df_val_reservado[target].copy()

# Datos sin etiqueta
X_unlabeled = df_unlabeled[features].copy()

# ==========================================
# ➕ VARIABLES DE INTERACCIÓN
# ==========================================
def add_interactions(df_temp):
    # Interacciones entre óxidos principales
    df_temp["SiO2_TiO2"] = df_temp["SiO2"] * df_temp["TiO2"]
    df_temp["MgO_CaO"] = df_temp["MgO"] * df_temp["CaO"]
    df_temp["Na2O_K2O"] = df_temp["Na2O"] * df_temp["K2O"]
    df_temp["SiO2_MgO"] = df_temp["SiO2"] * df_temp["MgO"]
    df_temp["TiO2_CaO"] = df_temp["TiO2"] * df_temp["CaO"]

    # Transformaciones individuales
    df_temp["Na2O_sq"] = df_temp["Na2O"] ** 2
    df_temp["K2O_sq"] = df_temp["K2O"] ** 2
    df_temp["TiO2_log"] = np.log1p(df_temp["TiO2"])
    df_temp["CaO_log"] = np.log1p(df_temp["CaO"])

    return df_temp


# Aplicar interacciones
X_labeled = add_interactions(X_labeled)
X_unlabeled = add_interactions(X_unlabeled)
X_labeled_orig = add_interactions(X_labeled_orig)

features = X_labeled.columns.tolist()

# ==========================================
# ⚖️ NORMALIZACIÓN
# ==========================================
scaler = QuantileTransformer(output_distribution="normal", random_state=42)

X_labeled = pd.DataFrame(scaler.fit_transform(X_labeled), columns=features, index=X_labeled.index)
X_unlabeled = pd.DataFrame(scaler.transform(X_unlabeled), columns=features, index=X_unlabeled.index)
X_labeled_orig = pd.DataFrame(scaler.transform(X_labeled_orig), columns=features, index=X_labeled_orig.index)

# ==========================================
# 🧠 OPTUNA (solo 5 hiperparámetros)
# ==========================================
print("\n====================================")
print("🧠 OPTIMIZACIÓN DE HIPERPARÁMETROS")
print("====================================")

def objective(trial):
    params = {
        "objective": "reg:squarederror",
        "n_estimators": trial.suggest_int("n_estimators", 1000, 2500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05),
        "max_depth": trial.suggest_int("max_depth", 5, 9),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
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
study.optimize(objective, n_trials=10)
best_params = study.best_params

print("\n✅ Mejores hiperparámetros encontrados:")
for k, v in best_params.items():
    print(f"   {k}: {v}")

# ==========================================
# 🚀 FASE 1: ENTRENAMIENTO SUPERVISADO
# ==========================================
print("\n====================================")
print("🚀 FASE 1: ENTRENAMIENTO SUPERVISADO")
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
    print(f"   📂 Fold {fold+1}: RMSE={rmse_scores[-1]:.4f}, R²={r2_scores[-1]:.4f}")

mean_rmse, mean_r2 = np.mean(rmse_scores), np.mean(r2_scores)
print(f"\n✅ RMSE promedio (Fase 1): {mean_rmse:.4f}")
print(f"✅ R² promedio (Fase 1): {mean_r2:.4f}")

# ==========================================
# 🔁 FASE 2: SEMI-SUPERVISADO
# ==========================================
print("\n====================================")
print("🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO")
print("====================================")

base_model = model
max_iterations = 20

for iteration in range(max_iterations):
    print(f"\n🔄 Iteración {iteration + 1}")
    base_model.fit(X_labeled, y_labeled)
    preds = base_model.predict(X_unlabeled)

    errors = np.abs(preds - np.mean(preds))
    conf_mask = errors < np.percentile(errors, 25)

    confident_samples = X_unlabeled[conf_mask]
    confident_targets = preds[conf_mask]

    if len(confident_samples) == 0:
        print("❌ No hay predicciones suficientemente confiables. Fin de iteraciones.")
        break

    print(f"✅ {len(confident_samples)} muestras añadidas al set de entrenamiento.")

    X_labeled = pd.concat([X_labeled, confident_samples])
    y_labeled = pd.concat([y_labeled, pd.Series(confident_targets, index=confident_samples.index)])

    X_unlabeled = X_unlabeled.drop(index=confident_samples.index)

print("\n🏁 Fase 2 completada.")

# ==========================================
# 📈 VALIDACIÓN FINAL CON LOS 75 DATOS RESERVADOS
# ==========================================
print("\n====================================")
print("📈 EVALUACIÓN FINAL (75 datos originales reservados)")
print("====================================")

rmse_scores_2, r2_scores_2 = [], []

for train_idx, val_idx in kf.split(X_labeled_orig):
    X_train = X_labeled
    y_train = y_labeled
    X_val = X_labeled_orig.iloc[val_idx]
    y_val = y_labeled_orig.iloc[val_idx]
    base_model.fit(X_train, y_train)
    y_pred = base_model.predict(X_val)

    rmse_scores_2.append(np.sqrt(mean_squared_error(y_val, y_pred)))
    r2_scores_2.append(r2_score(y_val, y_pred))

rmse_fase2 = np.mean(rmse_scores_2)
r2_fase2 = np.mean(r2_scores_2)

# ==========================================
# 📊 RESULTADOS FINALES
# ==========================================
print("\n====================================")
print("📊 RESULTADOS FINALES COMPARATIVOS")
print("====================================")
print(f"   RMSE Fase 1: {mean_rmse:.4f}")
print(f"   RMSE Fase 2 (75 datos): {rmse_fase2:.4f}")
print(f"   R²   Fase 1: {mean_r2:.4f}")
print(f"   R²   Fase 2 (75 datos): {r2_fase2:.4f}")
print("====================================")

# ==========================================
# 🔮 PREDICCIONES FINALES SOBRE SIN ETIQUETA
# ==========================================
features_original = ["SiO2", "TiO2", "MgO", "CaO", "Na2O", "K2O"]
base_model.fit(X_labeled, y_labeled)

X_unlabeled_original = df_unlabeled[features_original].copy()
X_unlabeled_original = add_interactions(X_unlabeled_original)
X_unlabeled_original = pd.DataFrame(
    scaler.transform(X_unlabeled_original),
    columns=X_unlabeled_original.columns,
    index=X_unlabeled_original.index
)

final_preds = base_model.predict(X_unlabeled_original)

resultados = df_unlabeled[[id_col] + features_original].copy()
resultados["Prediccion_Li_icpms"] = final_preds
resultados.to_excel("predicciones_Li_icpms.xlsx", index=False)

print(f"\n✅ Archivo 'predicciones_Li_icpms.xlsx' generado correctamente.")
print(f"   Total de muestras predichas: {len(resultados)}")
print("====================================")
print("✅ PROCESO COMPLETO FINALIZADO")
print("====================================")

# ==========================================
# 📈 IMPORTANCIA DE VARIABLES
# ==========================================
plt.figure(figsize=(10,6))
plot_importance(base_model, importance_type='gain', max_num_features=10)
plt.title("Importancia de Variables - Modelo XGBoost (por ganancia)")
plt.xlabel("Importancia promedio")
plt.ylabel("Variables")
plt.show()
