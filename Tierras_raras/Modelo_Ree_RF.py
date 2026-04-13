# ==========================================
# 📘 PROYECTO DE TÍTULO – RANDOM FOREST (REE)
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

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
# 🎯 VARIABLE OBJETIVO – sum_ree
# ==========================================
target = "sum_ree"

df = df[df[target].notnull()]
df = df[df[target] > 0]

df[target] = np.log10(df[target] + 1e-6)

# ==========================================
# 📐 FEATURES BASE (ÓXIDOS + GEO)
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
# ⚙️ FEATURE ENGINEERING (GEOQUÍMICO)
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
    "Zr_icpms","Hf_icpms","Th_icpms","U_icpms",
    "Nb_icpms","Ta_icpms","Rb_icpms","Cs_icpms",
    "Sr_icpms",
    "Co_icpms","Ni_icpms","Cu_icpms"
]

trace_features = [c for c in trace_features if c in df.columns]
numeric_features.extend(trace_features)

# ==========================================
# 🧪 CONTROL DE CALIDAD
# ==========================================
if "SUM (no water)" in df.columns:
    df = df[
        (df["SUM (no water)"] >= 94) &
        (df["SUM (no water)"] <= 102)
    ]

# ==========================================
# 🟧 DATASET COMPLETO (sin split)
# ==========================================
X = df[numeric_features].copy()
y = df[target].copy()

print(f"\n🔧 Total muestras: {len(X)}")

# ==========================================
# 🔄 NESTED CROSS-VALIDATION – RANDOM FOREST
# ==========================================
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)

outer_r2_scores   = []
outer_rmse_scores = []
oof_preds = np.full(len(y), np.nan)
best_params_all = []

optuna.logging.set_verbosity(optuna.logging.WARNING)

for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X)):
    X_train_fold = X.iloc[train_idx]
    y_train_fold = y.iloc[train_idx]
    X_val_fold   = X.iloc[val_idx]
    y_val_fold   = y.iloc[val_idx]

    print(f"\n{'='*55}")
    print(f"  FOLD EXTERNO {fold_idx + 1}/5")
    print(f"  Train: {len(X_train_fold)} muestras  |  Val: {len(X_val_fold)} muestras")
    print(f"{'='*55}")
    print(f"  Buscando hiperparámetros con Optuna (50 trials)...")

    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators":      trial.suggest_int("n_estimators", 300, 1200),
            "max_depth":         trial.suggest_int("max_depth", 5, 40),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features":      trial.suggest_float("max_features", 0.4, 1.0),
            "random_state": 42,
            "n_jobs": -1
        }
        rmses = []
        for tr, vl in inner_cv.split(X_train_fold):
            m = RandomForestRegressor(**params)
            m.fit(X_train_fold.iloc[tr], y_train_fold.iloc[tr])
            pred = m.predict(X_train_fold.iloc[vl])
            rmses.append(np.sqrt(mean_squared_error(y_train_fold.iloc[vl], pred)))
        return np.mean(rmses)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=100)

    best_params = study.best_params
    best_params_all.append(best_params)

    print(f"  Optuna listo. Mejor RMSE interno: {study.best_value:.4f}")
    print(f"  Mejores params: {best_params}")
    print(f"  Reentrenando en train_fold completo...")

    final_model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
    final_model.fit(X_train_fold, y_train_fold)

    y_pred_val = final_model.predict(X_val_fold)
    oof_preds[val_idx] = y_pred_val

    r2   = r2_score(y_val_fold, y_pred_val)
    rmse = np.sqrt(mean_squared_error(y_val_fold, y_pred_val))
    outer_r2_scores.append(r2)
    outer_rmse_scores.append(rmse)

    print(f"  Resultado fold {fold_idx + 1}: R²={r2:.3f}  RMSE={rmse:.3f}")
    if len(outer_r2_scores) > 1:
        print(f"  Acumulado hasta ahora: R²={np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}"
              f"  |  RMSE={np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")

print(f"\n{'='*55}")
print(f"  NESTED CV – RESULTADOS FINALES – REE (RF)")
print(f"{'='*55}")
print(f"  R²   medio: {np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}")
print(f"  RMSE medio: {np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")
print(f"  Folds individuales R²:   {[round(v,3) for v in outer_r2_scores]}")
print(f"  Folds individuales RMSE: {[round(v,3) for v in outer_rmse_scores]}")

# ==========================================
# 🚀 MODELO FINAL (todos los datos, para gráficos)
# ==========================================
model = RandomForestRegressor(**best_params_all[-1], random_state=42, n_jobs=-1)
model.fit(X, y)

# ==========================================
# 📊 GRÁFICOS
# ==========================================
os.makedirs("Tierras_raras/graficos", exist_ok=True)

# --- Real vs Predicho (OOF)
plt.figure(figsize=(8, 8))
plt.scatter(y, oof_preds, alpha=0.7, edgecolor='k')
mn = min(y.min(), np.nanmin(oof_preds))
mx = max(y.max(), np.nanmax(oof_preds))
plt.plot([mn, mx], [mn, mx], 'r--')
plt.xlabel("Ree Real (log)")
plt.ylabel("Ree Predicho (log)")
plt.title("Nested CV – OOF Predicciones vs Real – Random Forest (REE)")
plt.grid(alpha=0.3)
plt.savefig("Tierras_raras/graficos/REE_real vs predicho_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Gráfico 'Real vs Predicho' guardado")

# --- Importancia de variables (modelo final)
plt.figure(figsize=(14, 8))
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).head(25).plot(kind="bar")
plt.title("Importancia de Variables - Random Forest Final (REE)")
plt.savefig("Tierras_raras/graficos/REE_importancia_variables_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Importancia de Variables' guardado")

# --- Distribución espacial (todos los datos)
plt.figure(figsize=(8, 6))
plt.scatter(X["Longitude (X)"], X["Latitude (Y)"], c="blue", alpha=0.6)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial – Dataset completo (Random Forest REE)")
plt.grid(True)
plt.savefig("Tierras_raras/graficos/REE_distribucion_espacial_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Distribución Espacial' guardado")

# --- Matriz de correlación
plt.figure(figsize=(12, 10))
corr = X.corr()
cax = plt.matshow(corr, fignum=1, cmap='coolwarm')
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (RF)", pad=20)
plt.tight_layout()
plt.savefig("Tierras_raras/graficos/REE_correlacion_matrix_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")
print("\n✅ Ejecución completa – Random Forest REE con Nested Cross-Validation")

