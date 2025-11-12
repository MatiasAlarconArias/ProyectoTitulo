# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO SVM SEMI-SUPERVISADO (Optimizado para precisión)
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import QuantileTransformer
from sklearn.inspection import permutation_importance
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

X_labeled_orig = X_labeled.copy()
y_labeled_orig = y_labeled.copy()

# ==========================================
# ➕ VARIABLES DE INTERACCIÓN
# ==========================================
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
X_labeled_orig = add_interactions(X_labeled_orig)

features = X_labeled.columns.tolist()

# ==========================================
# ⚖️ NORMALIZACIÓN
# ==========================================
scaler = QuantileTransformer(output_distribution="normal", random_state=42)
X_labeled = pd.DataFrame(scaler.fit_transform(X_labeled), columns=features)
X_unlabeled = pd.DataFrame(scaler.transform(X_unlabeled), columns=features)
X_labeled_orig = pd.DataFrame(scaler.transform(X_labeled_orig), columns=features)

# ==========================================
# 🧠 OPTIMIZACIÓN DE HIPERPARÁMETROS (Optuna ampliado)
# ==========================================
print("\n====================================")
print("🧠 OPTIMIZACIÓN DE HIPERPARÁMETROS - SVM (precisión prioritaria)")
print("====================================")

def objective(trial):
    params = {
        "C": trial.suggest_float("C", 1e-3, 1000, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.001, 0.5, log=True),
        "kernel": trial.suggest_categorical("kernel", ["rbf", "poly"]),
        "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        "degree": trial.suggest_int("degree", 2, 5)
    }

    model = SVR(**params)
    kf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    rmse_scores = []

    for train_idx, val_idx in kf.split(X_labeled):
        X_train, X_val = X_labeled.iloc[train_idx], X_labeled.iloc[val_idx]
        y_train, y_val = y_labeled.iloc[train_idx], y_labeled.iloc[val_idx]
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))

    return np.mean(rmse_scores)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)  # 🔥 más exploración
best_params = study.best_params

print("\n✅ Mejores hiperparámetros encontrados:")
for k, v in best_params.items():
    print(f"   {k}: {v}")

# ==========================================
# 🚀 FASE 1: ENTRENAMIENTO SUPERVISADO
# ==========================================
print("\n====================================")
print("🚀 FASE 1: ENTRENAMIENTO SUPERVISADO - SVM")
print("====================================")

model = SVR(**best_params)
kf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)  # más repeticiones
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
print("🔁 FASE 2: SEMI-SUPERVISADO (40 iteraciones, precisión prioritaria)")
print("====================================")

base_model = model
max_iterations = 40

for iteration in range(max_iterations):
    print(f"\n🔄 Iteración {iteration + 1}")
    base_model.fit(X_labeled, y_labeled)
    preds = base_model.predict(X_unlabeled)

    errors = np.abs(preds - np.mean(preds))
    conf_mask = errors < np.percentile(errors, 30)  # permite más muestras

    confident_samples = X_unlabeled[conf_mask]
    confident_targets = preds[conf_mask]

    if len(confident_samples) == 0:
        print("❌ No hay predicciones confiables. Fin de iteraciones.")
        break

    print(f"✅ {len(confident_samples)} muestras añadidas al set de entrenamiento.")
    X_labeled = pd.concat([X_labeled, confident_samples])
    y_labeled = pd.concat([y_labeled, pd.Series(confident_targets, index=confident_samples.index)])
    X_unlabeled = X_unlabeled.drop(index=confident_samples.index)

print("\n🏁 Fase 2 completada.")

# ==========================================
# 📈 VALIDACIÓN FINAL (solo datos originales)
# ==========================================
print("\n====================================")
print("📈 VALIDACIÓN FINAL - DATOS ORIGINALES")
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
print(f"   RMSE Fase 2: {rmse_fase2:.4f}")
print(f"   R²   Fase 1: {mean_r2:.4f}")
print(f"   R²   Fase 2: {r2_fase2:.4f}")
print("====================================")

# ==========================================
# 📉 IMPORTANCIA DE VARIABLES (Permutation Importance)
# ==========================================
print("\n====================================")
print("📉 IMPORTANCIA DE VARIABLES - SVM (Permutation Importance extendido)")
print("====================================")

base_model.fit(X_labeled, y_labeled)
result = permutation_importance(
    base_model, X_labeled, y_labeled,
    n_repeats=50, random_state=42, scoring="r2"
)

importances = pd.DataFrame({
    "Variable": features,
    "Importancia_media": result.importances_mean,
    "Desviacion": result.importances_std
}).sort_values(by="Importancia_media", ascending=False)

plt.figure(figsize=(9, 6))
plt.barh(importances["Variable"], importances["Importancia_media"], xerr=importances["Desviacion"])
plt.xlabel("Importancia media (disminución de R²)")
plt.ylabel("Variables")
plt.title("Importancia de Variables - Modelo SVM (Permutation Importance extendido)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
