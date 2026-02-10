# ==========================================
# 📘 PROYECTO DE TÍTULO – XGBOOST (REE) FINAL
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score

import xgboost as xgb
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
# 🎯 VARIABLE OBJETIVO – SOLO REE
# ==========================================
target = "sum_ree"

df = df[df[target].notnull()]
df = df[df[target] > 0]

# Transformación logarítmica
df[target] = np.log10(df[target] + 1e-6)

# ==========================================
# 📐 FEATURES NUMÉRICOS BASE (ÓXIDOS + GEO)
# ==========================================
numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)","Latitude (Y)"
]

# Edad (opcional)
age_col = "Age  (Ma)"
if age_col in df.columns and df[age_col].isna().mean() < 0.5:
    df[age_col] = df[age_col].fillna(df[age_col].median())
    numeric_features.append(age_col)

# ==========================================
# ⚙️ FEATURE ENGINEERING (VALIDADO QUÍMICAMENTE)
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
# 🧪 TRAZAS NO-REE (PREDICTORES)
# ==========================================
trace_features = [
    # Accesorios / fraccionamiento
    "Zr_icpms","Hf_icpms","Th_icpms","U_icpms",
    "Nb_icpms","Ta_icpms","Rb_icpms","Cs_icpms",
    "Sr_icpms",

    # Contexto máfico / sulfídico
    "Co_icpms","Ni_icpms","Cu_icpms"
]

# Usar solo las que existan
trace_features = [c for c in trace_features if c in df.columns]
numeric_features.extend(trace_features)

# ==========================================
# 🧪 CONTROL DE CALIDAD GEOQUÍMICA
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
# 🧠 OPTUNA – XGBOOST
# ==========================================
def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0, 5),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
        "reg_lambda": trial.suggest_float("reg_lambda", 1, 10),
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1
    }

    model = xgb.XGBRegressor(**params)

    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmses = []

    for tr, vl in rkf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmses.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmses)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

print("\n🎯 Mejores parámetros XGBoost:")
print(study.best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = xgb.XGBRegressor(
    **study.best_params,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN
# ==========================================
y_pred = model.predict(X_test)

print("\n🧪 RESULTADOS FINALES – REE")
print(f"📘 R² Test: {r2_score(y_test, y_pred):.3f}")
print(f"📉 RMSE Test (log sum_ree): {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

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
plt.title("Evaluación Final - XGBoost (REE)")
plt.grid(alpha=0.3)
plt.savefig("Tierras_raras/graficos/real_vs_predicho_XGB.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Importancia de variables
plt.figure(figsize=(14,8))
importances = pd.Series(model.feature_importances_, index=X_train.columns)
importances.sort_values(ascending=False).head(20).plot(kind="bar")
plt.title("Importancia de Variables - XGBoost (REE)")
plt.savefig("Tierras_raras/graficos/importancia_variables_XGB.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Distribución espacial
plt.figure(figsize=(8,6))
plt.scatter(X_train["Longitude (X)"], X_train["Latitude (Y)"],
            c="blue", alpha=0.6, label="Training")
plt.scatter(X_test["Longitude (X)"], X_test["Latitude (Y)"],
            c="red", alpha=0.8, label="Testing")
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial - Train vs Test (XGBoost)")
plt.legend()
plt.grid(True)
plt.savefig("Tierras_raras/graficos/distribucion_espacial_XGB.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Matriz de correlación
plt.figure(figsize=(12,10))
corr = X_train.corr()
cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (REE)", pad=20)
plt.tight_layout()
plt.savefig("Tierras_raras/graficos/correlacion_matrix_XGB.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Ejecución completa – XGBoost REE con Feature Engineering")
