# ==========================================
# 📘 PROYECTO DE TÍTULO - XGBOOST SUPERVISADO (FINAL)
# ==========================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor, plot_importance
import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

features_base = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)", "Latitude (Y)"
]

categorical_cols = ["Geologycal_age","Sample_type","Rock_type"]
target = "Li_icpms"

# ==========================================
# 🧼 NORMALIZACIÓN DE CATEGÓRICAS
# ==========================================
for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()
    df[col] = df[col].fillna("unknown")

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
df["Geologycal_age"] = df["Geologycal_age"].apply(lambda x: age_map.get(x, "unknown"))

def map_rock(rt):
    if any(w in rt for w in ["andesite","basalt","dacite","rhyolite","lava"]):
        return "volcanic"
    if "tuff" in rt or "ignim" in rt or "pyro" in rt:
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
df_clean = df[(df[target] >= p_low) & (df[target] <= p_high)]

# ==========================================
# DIVISIÓN ETIQUETADOS
# ==========================================
df_labeled = df_clean[df_clean[target].notnull()].reset_index(drop=True)

# ==========================================
# 🟧 RESERVA DE TEST EXTERNO
# ==========================================
X_full = df_labeled[features_base + categorical_cols].copy()
y_full = df_labeled[target].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full, test_size=50, random_state=42
)

print(f"🔧 Muestras para entrenamiento: {len(X_train)}")

# ==========================================
# 🔤 ONE-HOT ENCODING
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
    ],
    remainder="passthrough"
)

preprocessor.fit(X_train)

X_train_encoded = preprocessor.transform(X_train)
X_test_encoded  = preprocessor.transform(X_test)

ohe_features = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols)
num_features = [col for col in X_train.columns if col not in categorical_cols]
feature_names = list(ohe_features) + num_features

X_train = pd.DataFrame(X_train_encoded, columns=feature_names)
X_test  = pd.DataFrame(X_test_encoded,  columns=feature_names)

# ==========================================
# FEATURE ENGINEERING CORREGIDO
# ==========================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()

    df_temp["SiO2_Al2O3"] = df_temp["SiO2"] * df_temp["Al2O3"]
    df_temp["Fe2O3_MgO"] = df_temp["Fe2O3"] / (df_temp["MgO"] + 1e-6)
    df_temp["P2O5_SiO2"] = df_temp["P2O5"] * df_temp["SiO2"]

    for col in features_base:
        df_temp[f"{col}_log"] = np.log1p(df_temp[col])
        df_temp[f"{col}_sq"] = df_temp[col] ** 2

    if "Longitude (X)" in df_temp.columns and "Latitude (Y)" in df_temp.columns:
        df_temp["Lon_sq"] = df_temp["Longitude (X)"] ** 2
        df_temp["Lat_sq"] = df_temp["Latitude (Y)"] ** 2
        df_temp["Lon_Lat_ratio"] = df_temp["Longitude (X)"] / (df_temp["Latitude (Y)"] + 1e-6)

    return df_temp

X_train = add_interactions(X_train)
X_test = add_interactions(X_test)

features = X_train.columns.tolist()

# ==========================================
# 🧠 OPTUNA TUNING
# ==========================================
print("\n🔧 OPTIMIZANDO MODELO...")

def objective(trial):
    params = {
        "objective": "reg:squarederror",
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10),
        "n_estimators": trial.suggest_int("n_estimators", 600, 2200),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": 0,
        "reg_lambda": 1,
        "gamma": 0,
        "min_child_weight": 1,
        "random_state": 42,
        "n_jobs": -1
    }

    model = XGBRegressor(**params)
    kf = RepeatedKFold(n_splits=3, n_repeats=2, random_state=42)
    rmse_list = []

    for tr, vl in kf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmse_list.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmse_list)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=30)

best_params = study.best_params
print("\n🎯 Mejores parámetros:", best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = XGBRegressor(**best_params)
model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN FINAL
# ==========================================
y_test_pred = model.predict(X_test)

print("\n🧪 RESULTADOS SOBRE TEST EXTERNO")
print(f"📘 R² Test: {r2_score(y_test, y_test_pred):.3f}")
print(f"📉 RMSE Test: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.3f}")

df_compare = pd.DataFrame({
    "Actual": y_test.reset_index(drop=True),
    "Predicted": pd.Series(y_test_pred).round(4)
})
print("\nValores reales vs predichos:")
print(df_compare.head(20).to_string(index=False))

# Crear carpeta si no existe
os.makedirs("graficos", exist_ok=True)

# Gráfico Real vs Predicho
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_test_pred, alpha=0.7, edgecolor='k')
mn = min(y_test.min(), y_test_pred.min())
mx = max(y_test.max(), y_test_pred.max())
plt.plot([mn, mx], [mn, mx], 'r--')
plt.xlabel("Li Real (Test)")
plt.ylabel("Li Predicho (Test)")
plt.title("Evaluación Final - XGBoost")
plt.grid(alpha=0.3)
plt.savefig("graficos/real vs predicho_XG.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# 📊 IMPORTANCIA DE VARIABLES
# ==========================================

plt.figure(figsize=(14,8))
plot_importance(model, max_num_features=25)
plt.title("Importancia de Variables - XGBoost Final Supervisado")
plt.savefig("graficos/importancia_variables_XG.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# 🌍 MAPA ESPACIAL – XGBOOST
# ==========================================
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
plt.savefig("graficos/distribucion_espacial_XG.png", dpi=300, bbox_inches="tight")
plt.close()