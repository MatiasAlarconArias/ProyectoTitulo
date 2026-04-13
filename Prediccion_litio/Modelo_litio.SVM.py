# ==========================================
# 📘 PROYECTO DE TÍTULO - SVM (SVR) SUPERVISADO
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
import optuna
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import os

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
    "Th_icpms","U_icpms","Rb_icpms","Cs_icpms",
    "Nb_icpms","Ta_icpms","Pb_icpms","Ba_icpms",
    "Sr_icpms","Zr_icpms","V_icpms","Hf_icpms"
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
    df[col] = df[col].astype(str).str.lower().str.strip()
    df[col] = df[col].fillna("unknown")

# ==========================================
# 🗂 AGRUPACIONES GEOLÓGICAS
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
df["Geologycal_age"] = df["Geologycal_age"].apply(lambda x: age_map.get(x, "unknown"))

def map_rock(rt):
    if any(w in rt for w in ["andesite","basalt","dacite","rhyolite","lava"]): return "volcanic"
    if "tuff" in rt or "ignim" in rt: return "pyroclastic"
    if any(w in rt for w in ["granite","granodior","gabbro","diorite"]): return "plutonic"
    if any(w in rt for w in ["gneiss","amphibolite"]): return "metamorphic"
    if "sediment" in rt: return "sedimentary"
    return "other"

df["Rock_type"] = df["Rock_type"].apply(map_rock)

def map_sample(st):
    if "lava" in st: return "lava"
    if "ignim" in st: return "ignimbrite"
    if "tuff" in st: return "pyroclastic"
    if "dike" in st: return "intrusive"
    return "other"

df["Sample_type"] = df["Sample_type"].apply(map_sample)

# ==========================================
# ✂️ FILTRO DE OUTLIERS DE LITIO
# ==========================================
p_low, p_high = df[target].quantile([0.025, 0.975])
df_clean = df[(df[target] >= p_low) & (df[target] <= p_high)]

if "SUM (no water)" in df_clean.columns:
    df_clean = df_clean[
        (df_clean["SUM (no water)"] >= 94) &
        (df_clean["SUM (no water)"] <= 102)
    ]

df_labeled = df_clean[df_clean[target].notnull()].reset_index(drop=True)

# ==========================================
# 🟧 TRAIN / TEST EXTERNO
# ==========================================
X = df_labeled[features_base + categorical_cols]
y = df_labeled[target]

print(f"\n🔧 Total muestras: {len(X)}")

# ==========================================
# ⚗️ FEATURE ENGINEERING QUÍMICO
# ==========================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()
    if {"Na2O","K2O"}.issubset(df_temp.columns):
        df_temp["Alkali_Sum"] = df_temp["Na2O"] + df_temp["K2O"]
    if {"MgO","Fe2O3"}.issubset(df_temp.columns):
        df_temp["Mg_Number"] = df_temp["MgO"] / (df_temp["MgO"] + df_temp["Fe2O3"] + 1e-6)
    if {"Al2O3","CaO","Na2O","K2O"}.issubset(df_temp.columns):
        df_temp["A_CNK_proxy"] = df_temp["Al2O3"] / (df_temp["CaO"] + df_temp["Na2O"] + df_temp["K2O"] + 1e-6)
    if {"K2O","MgO"}.issubset(df_temp.columns):
        df_temp["K_Mg_ratio"] = df_temp["K2O"] / (df_temp["MgO"] + 1e-6)
    return df_temp

# ==========================================
# 🔤 HELPER: OHE + IMPUTE + FEATURE ENG POR FOLD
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

    imp = SimpleImputer(strategy="median")
    X_tr = pd.DataFrame(imp.fit_transform(X_tr), columns=X_tr.columns)
    X_vl = pd.DataFrame(imp.transform(X_vl),     columns=X_vl.columns)

    X_tr = add_interactions(X_tr)
    X_vl = add_interactions(X_vl)
    X_vl = X_vl.reindex(columns=X_tr.columns, fill_value=0)
    return X_tr, X_vl

# ==========================================
# 🔄 NESTED CROSS-VALIDATION – SVM
# ==========================================
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)

outer_r2_scores   = []
outer_rmse_scores = []
y_arr    = y.reset_index(drop=True)
X_raw    = X.reset_index(drop=True)
oof_preds = np.full(len(y_arr), np.nan)
best_params_all = []
last_val_enc = None
last_y_vl    = None

optuna.logging.set_verbosity(optuna.logging.WARNING)

for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X_raw)):
    X_raw_tr = X_raw.iloc[train_idx].reset_index(drop=True)
    y_tr     = y_arr.iloc[train_idx].reset_index(drop=True)
    X_raw_vl = X_raw.iloc[val_idx].reset_index(drop=True)
    y_vl     = y_arr.iloc[val_idx].reset_index(drop=True)

    print(f"\n{'='*55}")
    print(f"  FOLD EXTERNO {fold_idx + 1}/5")
    print(f"  Train: {len(X_raw_tr)} muestras  |  Val: {len(X_raw_vl)} muestras")
    print(f"{'='*55}")
    print(f"  Buscando hiperparámetros con Optuna (50 trials)...")

    X_train_enc, X_val_enc = encode_fold(X_raw_tr, X_raw_vl, categorical_cols, X_raw.columns.tolist())

    # Escalar por fold (obligatorio para SVM)
    scaler_fold = StandardScaler()
    X_tr_sc = pd.DataFrame(scaler_fold.fit_transform(X_train_enc), columns=X_train_enc.columns)
    X_vl_sc = pd.DataFrame(scaler_fold.transform(X_val_enc),       columns=X_val_enc.columns)

    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        params = {
            "C":       trial.suggest_float("C", 1e-2, 1e3, log=True),
            "epsilon": trial.suggest_float("epsilon", 1e-3, 1.0, log=True),
            "gamma":   trial.suggest_float("gamma", 1e-4, 1.0, log=True),
            "kernel": "rbf"
        }
        rmses = []
        for tr, vl in inner_cv.split(X_tr_sc):
            m = SVR(**params)
            m.fit(X_tr_sc.iloc[tr], y_tr.iloc[tr])
            pred = m.predict(X_tr_sc.iloc[vl])
            rmses.append(np.sqrt(mean_squared_error(y_tr.iloc[vl], pred)))
        return np.mean(rmses)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=100)

    best_params = study.best_params
    best_params_all.append(best_params)

    print(f"  Optuna listo. Mejor RMSE interno: {study.best_value:.4f}")
    print(f"  Mejores params: {best_params}")
    print(f"  Reentrenando en train_fold completo...")

    fold_model = SVR(**best_params)
    fold_model.fit(X_tr_sc, y_tr)

    y_pred_val = fold_model.predict(X_vl_sc)
    oof_preds[val_idx] = y_pred_val

    r2   = r2_score(y_vl, y_pred_val)
    rmse = np.sqrt(mean_squared_error(y_vl, y_pred_val))
    outer_r2_scores.append(r2)
    outer_rmse_scores.append(rmse)

    # Guardar último fold para permutation importance
    last_val_enc = X_vl_sc
    last_y_vl    = y_vl

    print(f"  Resultado fold {fold_idx + 1}: R²={r2:.3f}  RMSE={rmse:.3f}")
    if len(outer_r2_scores) > 1:
        print(f"  Acumulado hasta ahora: R²={np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}"
              f"  |  RMSE={np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")

print(f"\n{'='*55}")
print(f"  NESTED CV – RESULTADOS FINALES – LITIO (SVM)")
print(f"{'='*55}")
print(f"  R²   medio: {np.mean(outer_r2_scores):.3f} ± {np.std(outer_r2_scores):.3f}")
print(f"  RMSE medio: {np.mean(outer_rmse_scores):.3f} ± {np.std(outer_rmse_scores):.3f}")
print(f"  Folds individuales R²:   {[round(v,3) for v in outer_r2_scores]}")
print(f"  Folds individuales RMSE: {[round(v,3) for v in outer_rmse_scores]}")

# ==========================================
# 🚀 MODELO FINAL (todos los datos, para gráficos)
# ==========================================
X_full_enc, _ = encode_fold(X_raw, X_raw.iloc[:1].reset_index(drop=True),
                             categorical_cols, X_raw.columns.tolist())
scaler_final = StandardScaler()
X_full_sc = pd.DataFrame(scaler_final.fit_transform(X_full_enc), columns=X_full_enc.columns)

bp = best_params_all[-1]
final_model = SVR(**bp)
final_model.fit(X_full_sc, y_arr)

# ==========================================
# 📊 GRÁFICOS DE VISUALIZACIÓN
# ==========================================
os.makedirs("Prediccion_litio/graficos", exist_ok=True)

# 1. Real vs Predicho (OOF)
plt.figure(figsize=(8, 8))
plt.scatter(y_arr, oof_preds, alpha=0.7, edgecolor='k')
mn = min(y_arr.min(), np.nanmin(oof_preds))
mx = max(y_arr.max(), np.nanmax(oof_preds))
plt.plot([mn, mx], [mn, mx], 'r--')
plt.xlabel("Li Real")
plt.ylabel("Li Predicho")
plt.title("Nested CV – OOF Predicciones vs Real – SVM (Li)")
plt.grid(alpha=0.3)
plt.savefig("Prediccion_litio/graficos/Li_real_vs_predicho_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Gráfico 'Real vs Predicho' guardado")

# 2. Permutation Importance (último fold val)
print("⏳ Calculando Permutation Importance (puede demorar)...")
perm_imp = permutation_importance(fold_model, last_val_enc, last_y_vl,
                                  n_repeats=10, random_state=42, n_jobs=-1)

sorted_idx = perm_imp.importances_mean.argsort()[::-1][:25]
plt.figure(figsize=(14, 8))
plt.bar(range(len(sorted_idx)), perm_imp.importances_mean[sorted_idx], align='center')
plt.xticks(range(len(sorted_idx)), last_val_enc.columns[sorted_idx], rotation=90)
plt.title("Permutation Importance - SVM (Top 25)")
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/Li_importancia_variables_SVM.png", dpi=300)
plt.show()
plt.close()

print("✅ Gráfico 'Importancia de Variables' guardado")

# 3. Distribución espacial (coordenadas del dataset crudo)
plt.figure(figsize=(8, 6))
plt.scatter(X["Longitude (X)"], X["Latitude (Y)"], c="blue", alpha=0.6)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial – Dataset completo (SVM Li)")
plt.grid(True)
plt.savefig("Prediccion_litio/graficos/Li_distribucion_espacial_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Distribución Espacial' guardado")

# 4. Matriz de Correlación
plt.figure(figsize=(12, 10))
corr = X_full_sc.corr()
cax = plt.matshow(corr, fignum=1, cmap='coolwarm')
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (SVM Li)", pad=20)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/Li_correlacion_matrix_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")
print("\n✅ Ejecución completa – SVM Litio con Nested Cross-Validation")

