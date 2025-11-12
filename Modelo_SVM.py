# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO SVM SEMI-SUPERVISADO (FASE 1 + FASE 2)
# ==========================================

import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split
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

# Separar etiquetados y no etiquetados
df_labeled = df[df[target].notnull()].copy()
df_unlabeled = df[df[target].isnull()].copy()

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
print("✅ Normalización completada con QuantileTransformer.")

# ==========================================
# ✂️ DIVISIÓN DE DATOS ETIQUETADOS (70/15/15)
# ==========================================
print("\n====================================")
print("✂️ DIVISIÓN DE DATOS ETIQUETADOS (70% Train, 15% Val, 15% Test)")
print("====================================")

X_temp, X_test, y_temp, y_test = train_test_split(X_labeled, y_labeled, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42)

print(f"✅ Tamaños: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")

# ==========================================
# 🧠 OPTUNA: BÚSQUEDA DE HIPERPARÁMETROS
# ==========================================
print("\n====================================")
print("🧠 OPTIMIZACIÓN DE HIPERPARÁMETROS PARA SVM")
print("====================================")

def objective(trial):
    params = {
        "C": trial.suggest_float("C", 0.1, 10.0, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.01, 0.5),
        "kernel": trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"]),
        "gamma": trial.suggest_categorical("gamma", ["scale", "auto"])
    }

    model = SVR(**params)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    return rmse

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=30)

best_params = study.best_params
print("\n✅ Mejores hiperparámetros encontrados:")
for k, v in best_params.items():
    print(f"   {k}: {v}")

# ==========================================
# 🚀 FASE 1: ENTRENAMIENTO FINAL + TESTEO
# ==========================================
print("\n====================================")
print("🚀 FASE 1: ENTRENAMIENTO FINAL Y TESTEO (SVM)")
print("====================================")

model = SVR(**best_params)
model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))

# Evaluación en test (nunca visto)
y_pred_test_f1 = model.predict(X_test)
rmse_test_f1 = np.sqrt(mean_squared_error(y_test, y_pred_test_f1))
r2_test_f1 = r2_score(y_test, y_pred_test_f1)

print(f"✅ RMSE (Fase 1 - Test): {rmse_test_f1:.4f}")
print(f"✅ R² (Fase 1 - Test): {r2_test_f1:.4f}")

# ==========================================
# 🔁 FASE 2: SEMI-SUPERVISADA
# ==========================================
print("\n====================================")
print("🔁 FASE 2: APRENDIZAJE SEMI-SUPERVISADO")
print("====================================")

# 1️⃣ Predicciones sobre datos sin etiqueta
if len(X_unlabeled) > 0:
    pseudo_preds = model.predict(X_unlabeled)
    X_pseudo = X_unlabeled.copy()
    y_pseudo = pd.Series(pseudo_preds, index=X_unlabeled.index)

    print(f"✅ {len(X_pseudo)} muestras pseudo-etiquetadas generadas.")

    # 2️⃣ Combinar con datos originales etiquetados
    X_train_f2 = pd.concat([X_labeled, X_pseudo])
    y_train_f2 = pd.concat([y_labeled, y_pseudo])

    # 3️⃣ Entrenar nuevamente el modelo con todo el conjunto ampliado
    model_f2 = SVR(**best_params)
    model_f2.fit(X_train_f2, y_train_f2)

    # 4️⃣ Evaluar en el mismo set de validación y test (solo etiquetados)
    y_pred_val_f2 = model_f2.predict(X_val)
    y_pred_test_f2 = model_f2.predict(X_test)

    rmse_val_f2 = np.sqrt(mean_squared_error(y_val, y_pred_val_f2))
    rmse_test_f2 = np.sqrt(mean_squared_error(y_test, y_pred_test_f2))
    r2_val_f2 = r2_score(y_val, y_pred_val_f2)
    r2_test_f2 = r2_score(y_test, y_pred_test_f2)

    print("\n📈 Resultados Fase 2:")
    print(f"✅ RMSE (Validación): {rmse_val_f2:.4f}")
    print(f"✅ RMSE (Test): {rmse_test_f2:.4f}")
    print(f"✅ R² (Validación): {r2_val_f2:.4f}")
    print(f"✅ R² (Test): {r2_test_f2:.4f}")

    # 5️⃣ Comparación directa Fase 1 vs Fase 2
    print("\n📊 Comparación directa:")
    print(f"   RMSE Test: F1 = {rmse_test_f1:.4f} → F2 = {rmse_test_f2:.4f}")
    print(f"   R² Test:   F1 = {r2_test_f1:.4f} → F2 = {r2_test_f2:.4f}")

else:
    print("⚠️ No hay datos sin etiqueta. Fase 2 omitida.")


