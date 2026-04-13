# ==========================================
# 📘 PROYECTO DE TÍTULO - XGBOOST SUPERVISADO
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
import optuna
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

# ==========================================
# 🧼 LIMPIEZA DE LÍMITES DE DETECCIÓN
# ==========================================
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
# 📐 DEFINICIÓN DE FEATURES
# ==========================================
base_numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)", "Latitude (Y)"
]

trace_features = [
    "Th_icpms","U_icpms",
    "Rb_icpms","Cs_icpms",
    "Nb_icpms","Ta_icpms",
    "Pb_icpms","Ba_icpms",
    "Sr_icpms","Zr_icpms",
    "V_icpms","Hf_icpms"
]
trace_features = [c for c in trace_features if c in df.columns]

age_col = "Age  (Ma)"
use_age = False
if age_col in df.columns:
    if df[age_col].isna().mean() < 0.5:
        df[age_col] = df[age_col].fillna(df[age_col].median())
        use_age = True

features_base = base_numeric_features + trace_features
if use_age:
    features_base.append(age_col)

categorical_cols = [
    "Geologycal_age","Sample_type",
    "Rock_type","Arc","Domain"
]

target = "Li_icpms"

# ==========================================
# 🧼 NORMALIZACIÓN DE CATEGÓRICAS
# ==========================================
for col in categorical_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
        .fillna("unknown")
    )

# ==========================================
# 🗂 AGRUPACIONES GEO-LÓGICAS
# ==========================================
age_map = {
    "devonian":"paleozoic","carboniferous":"paleozoic","permian":"paleozoic",
    "jurassic":"mesozoic","cretaceous":"mesozoic",
    "paleogene":"cenozoic","miocene":"cenozoic",
    "upper miocene":"cenozoic","lower miocene":"cenozoic",
    "middle miocene":"cenozoic","mio-pliocene":"cenozoic",
    "pliocene":"cenozoic","upper pliocene":"cenozoic",
    "lower pliocene":"cenozoic","quaternary":"cenozoic"
}
df["Geologycal_age"] = df["Geologycal_age"].apply(
    lambda x: age_map.get(x, "unknown")
)

def map_rock(rt):
    if any(w in rt for w in ["andesite","basalt","dacite","rhyolite","lava"]):
        return "volcanic"
    if any(w in rt for w in ["tuff","ignim","pyro"]):
        return "pyroclastic"
    if any(w in rt for w in ["granite","granodior","gabbro","diorite","monzon","tonalit"]):
        return "plutonic"
    if any(w in rt for w in ["gneiss","amphibolite","granulite","serpentinite"]):
        return "metamorphic"
    if "sediment" in rt:
        return "sedimentary"
    if "porphyr" in rt:
        return "porphyry"
    return "other"

df["Rock_type"] = df["Rock_type"].apply(map_rock)

def map_sample(st):
    if "lava" in st: return "lava"
    if "ignim" in st: return "ignimbrite"
    if "tuff" in st or "pyro" in st: return "pyroclastic"
    if "dike" in st or "intrus" in st: return "intrusive"
    if "brecc" in st: return "breccia"
    if any(w in st for w in ["gneiss","amphib","metam"]): return "metamorphic"
    if any(w in st for w in ["fm","formation","grupo","group"]): return "geologic_unit"
    return "other"

df["Sample_type"] = df["Sample_type"].apply(map_sample)

# ==========================================
# ✂️ OUTLIERS DE LITIO
# ==========================================
p_low, p_high = df[target].quantile([0.025, 0.975])
df_clean = df[
    (df[target] >= p_low) &
    (df[target] <= p_high)
]

if "SUM (no water)" in df_clean.columns:
    df_clean = df_clean[
        (df_clean["SUM (no water)"] >= 94) &
        (df_clean["SUM (no water)"] <= 102)
    ]

# ==========================================
# DIVISIÓN ETIQUETADOS
# ==========================================
df_labeled = df_clean[df_clean[target].notnull()].reset_index(drop=True)

X_full = df_labeled[features_base + categorical_cols].copy()
y_full = df_labeled[target].copy()

print(f"\n🔧 Total muestras: {len(X_full)}")

# ==========================================
# 🧪 FEATURE ENGINEERING QUÍMICO
# ==========================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()

    if {"Na2O","K2O"}.issubset(df_temp.columns):
        df_temp["Alkali_Sum"] = df_temp["Na2O"] + df_temp["K2O"]

    if {"MgO","Fe2O3"}.issubset(df_temp.columns):
        df_temp["Mg_Number"] = df_temp["MgO"] / (
            df_temp["MgO"] + df_temp["Fe2O3"] + 1e-6
        )

    if {"Al2O3","CaO","Na2O","K2O"}.issubset(df_temp.columns):
        df_temp["A_CNK_proxy"] = df_temp["Al2O3"] / (
            df_temp["CaO"] + df_temp["Na2O"] + df_temp["K2O"] + 1e-6
        )

    if {"K2O","MgO"}.issubset(df_temp.columns):
        df_temp["K_Mg_ratio"] = df_temp["K2O"] / (
            df_temp["MgO"] + 1e-6
        )

    return df_temp

# ==========================================
# 🔤 HELPER: OHE + FEATURE ENG POR FOLD
# ==========================================
def encode_fold(X_raw_tr, X_raw_vl, cat_cols, all_cols):
    prep = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)],
        remainder="passthrough"
    )
    prep.fit(X_raw_tr)
    ohe_cols   = list(prep.named_transformers_["cat"].get_feature_names_out(cat_cols))
    num_cols   = [c for c in all_cols if c not in cat_cols]
    feat_names = ohe_cols + num_cols

    X_tr = pd.DataFrame(prep.transform(X_raw_tr), columns=feat_names)
    X_vl = pd.DataFrame(prep.transform(X_raw_vl), columns=feat_names)

    X_tr = add_interactions(X_tr)
    X_vl = add_interactions(X_vl)
    X_vl = X_vl.reindex(columns=X_tr.columns, fill_value=0)
    return X_tr, X_vl

# ==========================================
# 🔄 NESTED CROSS-VALIDATION – XGBOOST
# ==========================================
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)

outer_r2_scores   = []
outer_rmse_scores = []
y_arr    = y_full.reset_index(drop=True)
X_full_r = X_full.reset_index(drop=True)
oof_preds = np.full(len(y_arr), np.nan)
best_params_all = []

optuna.logging.set_verbosity(optuna.logging.WARNING)

for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_full_r)):
    X_raw_tr = X_full_r.iloc[train_idx].reset_index(drop=True)
    y_tr     = y_arr.iloc[train_idx].reset_index(drop=True)
    X_raw_vl = X_full_r.iloc[val_idx].reset_index(drop=True)
    y_vl     = y_arr.iloc[val_idx].reset_index(drop=True)

    print(f"\n{'='*55}")
    print(f"  FOLD EXTERNO {fold_idx + 1}/5")
    print(f"  Train: {len(X_raw_tr)} muestras  |  Val: {len(X_raw_vl)} muestras")
    print(f"{'='*55}")
    print(f"  Buscando hiperparámetros con Optuna (50 trials)...")

    X_train_enc, X_val_enc = encode_fold(X_raw_tr, X_raw_vl, categorical_cols, X_full_r.columns.tolist())

    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 300, 1500),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 5.0),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.0, 5.0),
            "objective": "reg:squarederror",
            "random_state": 42,
            "n_jobs": -1,
            "tree_method": "hist"
        }
        rmses = []
        for tr, vl in inner_cv.split(X_train_enc):
            m = XGBRegressor(**params)
            m.fit(X_train_enc.iloc[tr], y_tr.iloc[tr], verbose=False)
            pred = m.predict(X_train_enc.iloc[vl])
            rmses.append(np.sqrt(mean_squared_error(y_tr.iloc[vl], pred)))
        return np.mean(rmses)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=100)

    best_params = study.best_params
    best_params_all.append(best_params)

    print(f"  Optuna listo. Mejor RMSE interno: {study.best_value:.4f}")
    print(f"  Mejores params: {best_params}")
    print(f"  Reentrenando en train_fold completo...")

    fold_model = XGBRegressor(
        **best_params,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )
    fold_model.fit(X_train_enc, y_tr)

    y_pred_val = fold_model.predict(X_val_enc)
    oof_preds[val_idx] = y_pred_val

    r2   = r2_score(y_vl, y_pred_val)
    rmse = np.sqrt(mean_squared_error(y_vl, y_pred_val))
    outer_r2_scores.append(r2)
    outer_rmse_scores.append(rmse)

    print(f"  Resultado fold {fold_idx + 1}: R²={r2:.3f}  RMSE={rmse:.3f}")
    if len(outer_r2_scores) > 1:
        print(f"  Acumulado hasta ahora: R²={np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}"
              f"  |  RMSE={np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")

print(f"\n{'='*55}")
print(f"  NESTED CV – RESULTADOS FINALES – LITIO (XGBoost)")
print(f"{'='*55}")
print(f"  R²   medio: {np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}")
print(f"  RMSE medio: {np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")
print(f"  Folds individuales R²:   {[round(v,3) for v in outer_r2_scores]}")
print(f"  Folds individuales RMSE: {[round(v,3) for v in outer_rmse_scores]}")

# ==========================================
# 🚀 MODELO FINAL (todos los datos, para gráficos)
# ==========================================
X_full_enc, _ = encode_fold(X_full_r, X_full_r.iloc[:1].reset_index(drop=True),
                             categorical_cols, X_full_r.columns.tolist())

model = XGBRegressor(
    **best_params_all[-1],
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)
model.fit(X_full_enc, y_arr)

# ============================================================
# 📊 GRÁFICOS DE VISUALIZACIÓN
# ============================================================
import os
os.makedirs("Prediccion_litio/graficos", exist_ok=True)

# 1. Real vs Predicho (OOF)
plt.figure(figsize=(8, 8))
plt.scatter(y_arr, oof_preds, alpha=0.7, edgecolor='k')
mn, mx = min(y_arr.min(), np.nanmin(oof_preds)), max(y_arr.max(), np.nanmax(oof_preds))
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Li real")
plt.ylabel("Li predicho")
plt.title("Nested CV – OOF Predicciones vs Real – XGBoost (Li)")
plt.grid(alpha=0.3)
plt.savefig("Prediccion_litio/graficos/Li_real_vs_predicho_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Real vs Predicho' guardado")

# 2. Importancia de Variables (modelo final)
plt.figure(figsize=(14, 8))
imp = pd.Series(model.feature_importances_, index=X_full_enc.columns)
imp.sort_values(ascending=False).head(25).plot(kind="bar")
plt.title("Importancia de Variables – XGBoost (Li)")
plt.grid(axis='y', alpha=0.3)
plt.savefig("Prediccion_litio/graficos/Li_importancia_variables_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Importancia de Variables' guardado")

# 3. Mapa Espacial (coordenadas del dataset crudo)
plt.figure(figsize=(8, 6))
plt.scatter(X_full["Longitude (X)"], X_full["Latitude (Y)"], c="blue", alpha=0.6)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial – Dataset completo (XGBoost Li)")
plt.grid(True)
plt.savefig("Prediccion_litio/graficos/Li_distribucion_espacial_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Distribución Espacial' guardado")

# 4. Matriz de Correlación
plt.figure(figsize=(12, 10))
corr = X_full_enc.corr()
cax = plt.matshow(corr, fignum=1, cmap='coolwarm')
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (XGBoost Li)", pad=20)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/Li_correlacion_matrix_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")
print("\n✅ Ejecución completa – XGBoost Litio con Nested Cross-Validation")

