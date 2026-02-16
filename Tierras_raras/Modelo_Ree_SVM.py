# ==========================================
# 📘 PROYECTO DE TÍTULO – SVM (REE)
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

# ------------------------------------------
# Limpieza de límites de detección (<, >)
# ------------------------------------------
def clean_detection_limits(val):
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("<"):
            try:
                return float(val.replace("<", "")) / 2
            except:
                return np.nan
        if val.startswith(">"):
            try:
                return float(val.replace(">", ""))
            except:
                return np.nan
    return val

df = df.applymap(clean_detection_limits)

# ==========================================
# 🎯 VARIABLE OBJETIVO
# ==========================================
target = "sum_ree"

df = df[df[target].notnull()]
df = df[df[target] > 0]

# Transformación logarítmica
df[target] = np.log10(df[target] + 1e-6)

# ==========================================
# 📐 FEATURES BASE
# ==========================================
numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)","Latitude (Y)"
]

# ==========================================
# ⚙️ FEATURE ENGINEERING
# ==========================================
df["Alkali_Sum"]   = df["Na2O"] + df["K2O"]
df["Fe_Mg_Ratio"]  = df["Fe2O3"] / (df["MgO"] + 1e-6)
df["Ca_Al_Ratio"]  = df["CaO"] / (df["Al2O3"] + 1e-6)
df["Silica_Index"] = df["SiO2"] / (df["Al2O3"] + df["CaO"] + 1e-6)

numeric_features.extend([
    "Alkali_Sum",
    "Fe_Mg_Ratio",
    "Ca_Al_Ratio",
    "Silica_Index"
])

# ==========================================
# 🧪 CONTROL DE CALIDAD (si existe)
# ==========================================
if "SUM (no water)" in df.columns:
    df = df[
        (df["SUM (no water)"] >= 94) &
        (df["SUM (no water)"] <= 102)
    ]

# ==========================================
# 🟧 TRAIN / TEST
# ==========================================
X = df[numeric_features].copy()
y = df[target].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=250, random_state=42
)

print(f"\n🔧 Entrenamiento: {len(X_train)} muestras")
print(f"🔧 Test: {len(X_test)} muestras")

# ==========================================
# 🧠 OPTUNA – SVM
# ==========================================
def objective(trial):

    C = trial.suggest_float("C", 1, 1000, log=True)
    epsilon = trial.suggest_float("epsilon", 0.001, 0.5, log=True)
    gamma = trial.suggest_float("gamma", 1e-4, 1, log=True)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("svr", SVR(
            kernel="rbf",
            C=C,
            epsilon=epsilon,
            gamma=gamma
        ))
    ])

    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmses = []

    for tr, vl in rkf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmses.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmses)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=60)

print("\n🎯 Mejores parámetros SVM:")
print(study.best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
final_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("svr", SVR(
        kernel="rbf",
        C=study.best_params["C"],
        epsilon=study.best_params["epsilon"],
        gamma=study.best_params["gamma"]
    ))
])

final_model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN
# ==========================================
y_pred = final_model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n🧪 RESULTADOS FINALES – SVM (REE)")
print(f"📘 R² Test: {r2:.3f}")
print(f"📉 RMSE Test (log sum_ree): {rmse:.3f}")

# Volver a ppm reales
y_test_real = 10**y_test
y_pred_real = 10**y_pred

df_compare_real = pd.DataFrame({
    "sum_ree_real_ppm": y_test_real,
    "sum_ree_pred_ppm": y_pred_real
}).reset_index(drop=True)

print(df_compare_real.head(20))

# ==========================================
# 📊 GRÁFICOS
# ==========================================
os.makedirs("Tierras_raras/graficos", exist_ok=True)

# --- Real vs Predicho
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("sum_ree Real (log)")
plt.ylabel("sum_ree Predicho (log)")
plt.title("Evaluación Final - SVM (REE)")
plt.grid(alpha=0.3)
plt.savefig("Tierras_raras/graficos/REE_real_vs_predicho_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Distribución espacial
plt.figure(figsize=(8,6))
plt.scatter(X_train["Longitude (X)"], X_train["Latitude (Y)"],
            alpha=0.6, label="Training")
plt.scatter(X_test["Longitude (X)"], X_test["Latitude (Y)"],
            alpha=0.8, label="Testing")
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial - Train vs Test (SVM)")
plt.legend()
plt.grid(True)
plt.savefig("Tierras_raras/graficos/REE_distribucion_espacial_SVM.png",
            dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Matriz de correlación
plt.figure(figsize=(12,10))
corr = X_train.corr()
cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns,
           rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns,
           fontsize=8)
plt.title("Matriz de Correlación - Features (REE)", pad=20)
plt.tight_layout()
plt.savefig("Tierras_raras/graficos/REE_correlacion_matrix_SVM.png",
            dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Ejecución completa – SVM REE finalizada")
