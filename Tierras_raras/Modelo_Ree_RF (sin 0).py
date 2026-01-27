import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

# ------------------------------------------
# Limpieza de límites de detección (<10)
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

# Transformación logarítmica (sum_ree es log-normal)
df = df[df[target].notnull()]
df = df[df[target] > 0]
df[target] = np.log10(df[target] + 1e-6)


# ==========================================
# 📐 DEFINICIÓN DE FEATURES (SIN LEAKAGE)
# ==========================================

# Óxidos mayores + coordenadas
base_numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)", "Latitude (Y)"
]

# Edad (solo si no está muy incompleta)
age_col = "Age  (Ma)"
use_age = False
if age_col in df.columns:
    if df[age_col].isna().mean() < 0.5:
        df[age_col] = df[age_col].fillna(df[age_col].median())
        use_age = True

features_base = base_numeric_features.copy()
if use_age:
    features_base.append(age_col)

# Variables categóricas de contexto geológico
categorical_cols = [
    "Geologycal_age",
    "Sample_type",
    "Rock_type",
    "Arc",
    "Domain"
]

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
    "pliocene":"cenozoic","quaternary":"cenozoic"
}
df["Geologycal_age"] = df["Geologycal_age"].apply(
    lambda x: age_map.get(x, "unknown")
)

def map_rock(rt):
    if any(w in rt for w in ["basalt","andesite","dacite","rhyolite"]):
        return "volcanic"
    if any(w in rt for w in ["granite","granodiorite","diorite","gabbro"]):
        return "plutonic"
    if any(w in rt for w in ["gneiss","amphibolite","granulite"]):
        return "metamorphic"
    if "sediment" in rt:
        return "sedimentary"
    return "other"

df["Rock_type"] = df["Rock_type"].apply(map_rock)

# ==========================================
# ✂️ FILTROS DE CALIDAD GEOQUÍMICA
# ==========================================

# Balance de óxidos
if "SUM (no water)" in df.columns:
    df = df[
        (df["SUM (no water)"] >= 94) &
        (df["SUM (no water)"] <= 102)
    ]

# ==========================================
# 🟧 TRAIN / TEST
# ==========================================
X = df[features_base + categorical_cols].copy()
y = df[target].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=50, random_state=42
)

print(f"\n🔧 Muestras para entrenamiento: {len(X_train)}\n")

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

X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc  = preprocessor.transform(X_test)

ohe_features = preprocessor.named_transformers_["cat"] \
    .get_feature_names_out(categorical_cols)
num_features = [c for c in X_train.columns if c not in categorical_cols]
feature_names = list(ohe_features) + num_features

X_train = pd.DataFrame(X_train_enc, columns=feature_names)
X_test  = pd.DataFrame(X_test_enc,  columns=feature_names)

# ==========================================
# 🧠 OPTUNA — RANDOM FOREST
# ==========================================
def objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
        "max_depth": trial.suggest_int("max_depth", 4, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt","log2",None]
        ),
        "bootstrap": trial.suggest_categorical("bootstrap",[True,False]),
        "random_state": 42,
        "n_jobs": -1
    }

    model = RandomForestRegressor(**params)
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)

    rmses = []
    for tr, vl in rkf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmses.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmses)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = RandomForestRegressor(**study.best_params)
model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN
# ==========================================
y_pred = model.predict(X_test)

print(f"R² Test: {r2_score(y_test, y_pred):.3f}")
print(f"RMSE Test (log sum_ree): {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")
