# ==========================================
# 📘 PROYECTO DE TÍTULO - XGBOOST SUPERVISADO FINAL
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.metrics import mean_squared_error, r2_score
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
    "MgO","CaO","Na2O","K2O","P2O5"
]

categorical_cols = ["Geologycal_age","Sample_type","Rock_type"]
target = "Li_icpms"
id_col = "Sample"

# ==========================================
# 🧼 NORMALIZACIÓN DE CATEGÓRICAS
# ==========================================
for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()
    df[col] = df[col].fillna("unknown")

# ==========================================
# 🗂 AGRUPACIONES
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
    if "lava" in st:
        return "lava"
    if "ignim" in st:
        return "ignimbrite"
    if "tuff" in st or "pyro" in st:
        return "pyroclastic"
    if "dike" in st or "intrus" in st:
        return "intrusive"
    if "brecc" in st:
        return "breccia"
    if any(w in st for w in ["gneiss","amphib","metam"]):
        return "metamorphic"
    if any(w in st for w in ["fm","formation","grupo","group"]):
        return "geologic_unit"
    return "other"

df["Sample_type"] = df["Sample_type"].apply(map_sample)

# ==========================================
# ✂️ OUTLIERS DE LITIO
# ==========================================
p_low, p_high = df[target].quantile([0.025, 0.975])
df_clean = df[(df[target] >= p_low) & (df[target] <= p_high)]

# ==========================================
# DIVISIÓN ETIQUETADOS / NO ETIQUETADOS
# ==========================================
df_labeled = df_clean[df_clean[target].notnull()]
df_unlabeled = df_clean[df_clean[target].isnull()]

X = df_labeled[features_base + categorical_cols].copy()
y = df_labeled[target].copy()

# ==========================================
# 🔤 LABEL ENCODING
# ==========================================
encoders = {}

for col in categorical_cols:
    enc = LabelEncoder()
    X[col] = enc.fit_transform(X[col].astype(str))
    encoders[col] = enc

# ==========================================
# FEATURE ENGINEERING
# ==========================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()

    df_temp["SiO2_Al2O3"] = df_temp["SiO2"] * df_temp["Al2O3"]
    df_temp["Fe2O3_MgO"] = df_temp["Fe2O3"] / (df_temp["MgO"]+1e-6)
    df_temp["P2O5_SiO2"] = df_temp["P2O5"] * df_temp["SiO2"]

    for col in features_base:
        df_temp[f"{col}_log"] = np.log1p(df_temp[col])
        df_temp[f"{col}_sq"] = df_temp[col] ** 2

    for col in categorical_cols:
        df_temp[f"{col}_SiO2"] = df_temp[col] * df_temp["SiO2"]
        df_temp[f"{col}_K2O"] = df_temp[col] * df_temp["K2O"]

    return df_temp

X = add_interactions(X)
features = X.columns.tolist()

# ==========================================
# ⚖️ NORMALIZACIÓN
# ==========================================
scaler = QuantileTransformer(output_distribution="normal", random_state=42)
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=features)

# ==========================================
# 🧠 OPTUNA – TUNING
# ==========================================
print("\n🔧 OPTIMIZANDO MODELO...")

def objective(trial):
    params = {
        "objective":"reg:squarederror",
        "max_depth":trial.suggest_int("max_depth",5,12),
        "learning_rate":trial.suggest_float("learning_rate",0.01,0.1),
        "n_estimators":trial.suggest_int("n_estimators",800,2500),
        "subsample":trial.suggest_float("subsample",0.6,1.0),
        "colsample_bytree":trial.suggest_float("colsample_bytree",0.6,1.0),
        "reg_alpha":trial.suggest_float("reg_alpha",0,10),
        "reg_lambda":trial.suggest_float("reg_lambda",0,10),
        "random_state":42,
        "n_jobs":-1
    }

    model = XGBRegressor(**params)

    kf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmse_list = []

    for tr,vl in kf.split(X_scaled):
        model.fit(X_scaled.iloc[tr], y.iloc[tr])
        pred = model.predict(X_scaled.iloc[vl])
        rmse_list.append(np.sqrt(mean_squared_error(y.iloc[vl], pred)))

    return np.mean(rmse_list)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=35)

best_params = study.best_params
print("\n🎯 Mejores parámetros:", best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = XGBRegressor(**best_params)
model.fit(X_scaled, y)

# ==========================================
# 📈 VALIDACIÓN FINAL (CV)
# ==========================================
print("\n📈 VALIDACIÓN FINAL: CROSS-VALIDATION")

kf = RepeatedKFold(n_splits=6, n_repeats=5, random_state=42)

r2_scores = []
rmse_scores = []

for tr,vl in kf.split(X_scaled):
    model.fit(X_scaled.iloc[tr], y.iloc[tr])
    pred = model.predict(X_scaled.iloc[vl])

    r2_scores.append(r2_score(y.iloc[vl], pred))
    rmse_scores.append(np.sqrt(mean_squared_error(y.iloc[vl], pred)))

print(f"\n🔥 R² Final Promedio (CV): {np.mean(r2_scores):.3f}")
print(f"🔥 RMSE Final Promedio (CV): {np.mean(rmse_scores):.3f}")

# ==========================================
# 📊 IMPORTANCIA DE VARIABLES
# ==========================================
plt.figure(figsize=(14,8))
plot_importance(model, max_num_features=25)
plt.title("Importancia de Variables - XGBoost Final Supervisado")
plt.show()
