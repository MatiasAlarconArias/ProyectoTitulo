# ==========================================
# 📘 PROYECTO DE TÍTULO – SVM (REE)
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold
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
# 🟧 DATASET COMPLETO (sin split)
# ==========================================
X = df[numeric_features].copy()
y = df[target].copy()

print(f"\n🔧 Total muestras: {len(X)}")

# ==========================================
# 🔄 NESTED CROSS-VALIDATION – SVM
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
        C       = trial.suggest_float("C", 1, 1000, log=True)
        epsilon = trial.suggest_float("epsilon", 0.001, 0.5, log=True)
        gamma   = trial.suggest_float("gamma", 1e-4, 1, log=True)

        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler",  StandardScaler()),
            ("svr", SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma))
        ])

        rmses = []
        for tr, vl in inner_cv.split(X_train_fold):
            pipe.fit(X_train_fold.iloc[tr], y_train_fold.iloc[tr])
            pred = pipe.predict(X_train_fold.iloc[vl])
            rmses.append(np.sqrt(mean_squared_error(y_train_fold.iloc[vl], pred)))
        return np.mean(rmses)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=100)

    best_params = study.best_params
    best_params_all.append(best_params)

    print(f"  Optuna listo. Mejor RMSE interno: {study.best_value:.4f}")
    print(f"  Mejores params: {best_params}")
    print(f"  Reentrenando en train_fold completo...")

    fold_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("svr", SVR(
            kernel="rbf",
            C=best_params["C"],
            epsilon=best_params["epsilon"],
            gamma=best_params["gamma"]
        ))
    ])
    fold_pipe.fit(X_train_fold, y_train_fold)

    y_pred_val = fold_pipe.predict(X_val_fold)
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
print(f"  NESTED CV – RESULTADOS FINALES – SVM (REE)")
print(f"{'='*55}")
print(f"  R²   medio: {np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}")
print(f"  RMSE medio: {np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")
print(f"  Folds individuales R²:   {[round(v,3) for v in outer_r2_scores]}")
print(f"  Folds individuales RMSE: {[round(v,3) for v in outer_rmse_scores]}")

# ==========================================
# 🚀 MODELO FINAL (todos los datos, para gráficos)
# ==========================================
bp = best_params_all[-1]
final_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
    ("svr", SVR(kernel="rbf", C=bp["C"], epsilon=bp["epsilon"], gamma=bp["gamma"]))
])
final_model.fit(X, y)

# ==========================================
# 📊 GRÁFICOS
# ==========================================
os.makedirs("Tierras_raras/graficos", exist_ok=True)

# --- Real vs Predicho (OOF)
plt.figure(figsize=(8, 8))
plt.scatter(y, oof_preds, alpha=0.7, edgecolor="k")
mn = min(y.min(), np.nanmin(oof_preds))
mx = max(y.max(), np.nanmax(oof_preds))
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("sum_ree Real (log)")
plt.ylabel("sum_ree Predicho (log)")
plt.title("Nested CV – OOF Predicciones vs Real – SVM (REE)")
plt.grid(alpha=0.3)
plt.savefig("Tierras_raras/graficos/REE_real_vs_predicho_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Distribución espacial (todos los datos)
plt.figure(figsize=(8, 6))
plt.scatter(X["Longitude (X)"], X["Latitude (Y)"], alpha=0.6)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial – Dataset completo (SVM REE)")
plt.grid(True)
plt.savefig("Tierras_raras/graficos/REE_distribucion_espacial_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Matriz de correlación
plt.figure(figsize=(12, 10))
corr = X.corr()
cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (REE)", pad=20)
plt.tight_layout()
plt.savefig("Tierras_raras/graficos/REE_correlacion_matrix_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Ejecución completa – SVM REE con Nested Cross-Validation")
