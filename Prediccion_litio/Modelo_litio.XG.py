# ==========================================
# 📘 PROYECTO DE TÍTULO - XGBOOST SUPERVISADO
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedKFold, train_test_split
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

X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full, test_size=50, random_state=42
)

print(f"\n🔧 Muestras para entrenamiento: {len(X_train)}")
print(f"🔧 Muestras para test: {len(X_test)}\n")

# ==========================================
# 🔤 ONE-HOT ENCODING
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)
    ],
    remainder="passthrough"
)

preprocessor.fit(X_train)

X_train = pd.DataFrame(
    preprocessor.transform(X_train),
    columns=(
        list(
            preprocessor.named_transformers_["cat"]
            .get_feature_names_out(categorical_cols)
        ) +
        [c for c in X_full.columns if c not in categorical_cols]
    )
)

X_test = pd.DataFrame(
    preprocessor.transform(X_test),
    columns=X_train.columns
)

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

X_train = add_interactions(X_train)
X_test  = add_interactions(X_test)

# ==========================================
# 🧠 OPTUNA — XGBOOST
# ==========================================
print("\n🔧 OPTIMIZANDO MODELO (XGBoost)...")

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
        "objective": "reg:squarederror",
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist"
    }

    model = XGBRegressor(**params)

    kf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmses = []

    for tr, vl in kf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr], verbose=False)
        pred = model.predict(X_train.iloc[vl])
        rmses.append(
            np.sqrt(mean_squared_error(y_train.iloc[vl], pred))
        )

    return np.mean(rmses)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

best_params = study.best_params
print("\n🎯 Mejores parámetros (XGBoost):", best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = XGBRegressor(
    **best_params,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN FINAL
# ==========================================
y_test_pred = model.predict(X_test)

print("\n🧪 RESULTADOS SOBRE TEST EXTERNO (XGBoost)")
print(f"📘 R² Test: {r2_score(y_test, y_test_pred):.3f}")
print(f"📉 RMSE Test: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.3f}")

df_compare = pd.DataFrame({
    "Li_real": y_test.values,
    "Li_pred": y_test_pred
})

print("\n🔍 Primeras comparaciones real vs predicho:")
print(df_compare.head(20))


# ============================================================
# 📊 GRÁFICOS DE VISUALIZACIÓN
# ============================================================
import os
if not os.path.exists("graficos"):
    os.makedirs("graficos")

# 1. Gráfico Real vs Predicho
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_test_pred, alpha=0.7, edgecolor='k')
mn, mx = min(y_test.min(), y_test_pred.min()), max(y_test.max(), y_test_pred.max())
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Li real")
plt.ylabel("Li predicho")
plt.title("XGBoost – Real vs Predicho")
plt.grid(alpha=0.3)
plt.savefig("Prediccion_litio/graficos/Li_real_vs_predicho_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Real vs Predicho' guardado")


# 2. Importancia de Variables
plt.figure(figsize=(14,8))
imp = pd.Series(model.feature_importances_, index=X_train.columns)
imp.sort_values(ascending=False).head(25).plot(kind="bar")
plt.title("Importancia de Variables – XGBoost")
plt.grid(axis='y', alpha=0.3)
plt.savefig("Prediccion_litio/graficos/Li_importancia_variables_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Importancia de Variables' guardado")

# 3. Mapa Espacial
plt.figure(figsize=(8,6))
plt.scatter(X_train["Longitude (X)"], X_train["Latitude (Y)"],
            c="blue", label="Training", alpha=0.6)
plt.scatter(X_test["Longitude (X)"], X_test["Latitude (Y)"],
            c="red", label="Testing", alpha=0.8)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial - Train vs Test (XGBoost)")
plt.legend()
plt.grid(True)
plt.savefig("Prediccion_litio/graficos/Li_distribucion_espacial_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Distribución Espacial' guardado")

# 4. Matriz de Correlación
plt.figure(figsize=(12, 10))
corr = X_train.corr()
cax = plt.matshow(corr, fignum=1, cmap='coolwarm')
plt.colorbar(cax)
# Rotamos etiquetas
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (XGBoost)", pad=20)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/Li_correlacion_matrix_XG.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")

