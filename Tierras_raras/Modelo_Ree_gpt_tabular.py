# ==========================================
# 📘 PROYECTO DE TÍTULO – TABNET (REE) FINAL
# ==========================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from pytorch_tabnet.tab_model import TabNetRegressor
import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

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

df[target] = np.log10(df[target] + 1e-6)

# ==========================================
# 📐 FEATURES NUMÉRICOS BASE (ÓXIDOS + GEO)
# ==========================================
numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)","Latitude (Y)"
]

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
    "Zr_icpms","Hf_icpms","Th_icpms","U_icpms",
    "Nb_icpms","Ta_icpms","Rb_icpms","Cs_icpms",
    "Sr_icpms",
    "Co_icpms","Ni_icpms","Cu_icpms"
]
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
# 🟧 DATASET COMPLETO
# ==========================================
X_full = df[numeric_features].copy().fillna(0).astype(np.float32)
y_full = df[target].copy().reset_index(drop=True)
X_full = X_full.reset_index(drop=True)

print(f"\n🔧 Total muestras: {len(X_full)}")

# ==========================================
# 🔄 NESTED CROSS-VALIDATION – TABNET
# ==========================================
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)

outer_r2_scores   = []
outer_rmse_scores = []
oof_preds = np.full(len(y_full), np.nan)
best_params_all   = []

optuna.logging.set_verbosity(optuna.logging.WARNING)

for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_full)):
    X_train_fold = X_full.iloc[train_idx].values
    y_train_fold = y_full.iloc[train_idx].values.reshape(-1, 1)
    X_val_fold   = X_full.iloc[val_idx].values
    y_val_fold   = y_full.iloc[val_idx].values

    print(f"\n{'='*55}")
    print(f"  FOLD EXTERNO {fold_idx + 1}/5")
    print(f"  Train: {len(train_idx)} muestras  |  Val: {len(val_idx)} muestras")
    print(f"{'='*55}")
    print(f"  Buscando hiperparámetros con Optuna (30 trials)...")

    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        n_d = trial.suggest_int("n_d", 8, 64)
        params = {
            "n_d":              n_d,
            "n_a":              n_d,
            "n_steps":          trial.suggest_int("n_steps", 3, 8),
            "gamma":            trial.suggest_float("gamma", 1.0, 2.0),
            "lambda_sparse":    trial.suggest_float("lambda_sparse", 1e-5, 1e-3, log=True),
            "optimizer_params": {"lr": trial.suggest_float("lr", 1e-4, 5e-2, log=True)},
            "mask_type":        trial.suggest_categorical("mask_type", ["sparsemax", "entmax"]),
            "seed": 42,
            "verbose": 0,
        }
        rmses = []
        for tr, vl in inner_cv.split(X_train_fold):
            bs = min(256, max(32, len(tr) // 4))
            m = TabNetRegressor(**params)
            m.fit(
                X_train_fold[tr], y_train_fold[tr],
                eval_set=[(X_train_fold[vl], y_train_fold[vl])],
                max_epochs=200,
                patience=20,
                batch_size=bs,
                virtual_batch_size=bs // 2,
            )
            pred = m.predict(X_train_fold[vl]).flatten()
            rmses.append(np.sqrt(mean_squared_error(y_train_fold[vl].flatten(), pred)))
        return np.mean(rmses)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=100)

    bp = study.best_params
    best_params = {
        "n_d":              bp["n_d"],
        "n_a":              bp["n_d"],
        "n_steps":          bp["n_steps"],
        "gamma":            bp["gamma"],
        "lambda_sparse":    bp["lambda_sparse"],
        "optimizer_params": {"lr": bp["lr"]},
        "mask_type":        bp["mask_type"],
        "seed": 42,
        "verbose": 0,
    }
    best_params_all.append(best_params)

    print(f"  Optuna listo. Mejor RMSE interno: {study.best_value:.4f}")
    print(f"  Mejores params: n_d={bp['n_d']}, n_steps={bp['n_steps']}, lr={bp['lr']:.5f}, mask={bp['mask_type']}")
    print(f"  Reentrenando en train_fold completo...")

    bs_final = min(256, max(32, len(X_train_fold) // 4))
    fold_model = TabNetRegressor(**best_params)
    fold_model.fit(
        X_train_fold,
        y_train_fold,
        eval_set=[(X_val_fold, y_val_fold.reshape(-1, 1))],
        max_epochs=500,
        patience=50,
        batch_size=bs_final,
        virtual_batch_size=bs_final // 2,
    )

    y_pred_val = fold_model.predict(X_val_fold).flatten()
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
print(f"  NESTED CV – RESULTADOS FINALES – REE (TabNet)")
print(f"{'='*55}")
print(f"  R²   medio: {np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}")
print(f"  RMSE medio: {np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")
print(f"  Folds individuales R²:   {[round(v,3) for v in outer_r2_scores]}")
print(f"  Folds individuales RMSE: {[round(v,3) for v in outer_rmse_scores]}")

# ==========================================
# 🚀 MODELO FINAL (todos los datos)
# ==========================================
bs_full = min(256, max(32, len(X_full) // 4))
model = TabNetRegressor(**best_params_all[-1])
model.fit(
    X_full.values,
    y_full.values.reshape(-1, 1),
    max_epochs=500,
    patience=50,
    batch_size=bs_full,
    virtual_batch_size=bs_full // 2,
)

# ==========================================
# 📊 GRÁFICOS
# ==========================================
os.makedirs("Tierras_raras/graficos", exist_ok=True)

# --- Real vs Predicho (OOF)
plt.figure(figsize=(8, 8))
plt.scatter(y_full, oof_preds, alpha=0.7, edgecolor="k")
mn = min(y_full.min(), np.nanmin(oof_preds))
mx = max(y_full.max(), np.nanmax(oof_preds))
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("sum_ree Real (log)")
plt.ylabel("sum_ree Predicho (log)")
plt.title("Nested CV – OOF Predicciones vs Real – TabNet (REE)")
plt.grid(alpha=0.3)
plt.savefig("Tierras_raras/graficos/REE_real_vs_predicho_TabNet.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Importancia de variables (modelo final)
plt.figure(figsize=(14, 8))
importances = pd.Series(model.feature_importances_, index=X_full.columns)
importances.sort_values(ascending=False).head(20).plot(kind="bar")
plt.title("Importancia de Variables - TabNet (REE)")
plt.tight_layout()
plt.savefig("Tierras_raras/graficos/REE_importancia_variables_TabNet.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Distribución espacial
plt.figure(figsize=(8, 6))
plt.scatter(X_full["Longitude (X)"], X_full["Latitude (Y)"], c="blue", alpha=0.6)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial – Dataset completo (TabNet REE)")
plt.grid(True)
plt.savefig("Tierras_raras/graficos/REE_distribucion_espacial_TabNet.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

# --- Matriz de correlación
plt.figure(figsize=(12, 10))
corr = X_full.corr()
cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (TabNet REE)", pad=20)
plt.tight_layout()
plt.savefig("Tierras_raras/graficos/REE_correlacion_matrix_TabNet.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Ejecución completa – TabNet REE con Nested Cross-Validation")
