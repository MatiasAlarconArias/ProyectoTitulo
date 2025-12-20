# ============================================================
# 📘 PROYECTO DE TÍTULO
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBRegressor
import optuna


# ============================================================
# 2. CARGA DE DATOS
# ============================================================
df = pd.read_excel("base-de-datos.xlsx")


# ============================================================
# 3. DEFINICIÓN DE VARIABLES
# ============================================================
target = "Li_icpms"

base_numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)", "Latitude (Y)"
]

trace_features = [
    "Th_icpms","U_icpms","Rb_icpms","Cs_icpms",
    "Nb_icpms","Ta_icpms","Pb_icpms",
    "Ba_icpms","Sr_icpms","Zr_icpms"
]

categorical_cols = [
    "Geologycal_age","Sample_type",
    "Rock_type","Arc","Domain"
]

age_col = "Age  (Ma)"
use_age = False
if age_col in df.columns and df[age_col].isna().mean() < 0.5:
    df[age_col] = df[age_col].fillna(df[age_col].median())
    use_age = True

features_base = base_numeric_features + trace_features
if use_age:
    features_base.append(age_col)

base_for_fe = base_numeric_features.copy()
if use_age:
    base_for_fe.append(age_col)


# ============================================================
# 4. LIMPIEZA Y NORMALIZACIÓN DE CATEGÓRICAS
# ============================================================
for col in categorical_cols:
    df[col] = (
        df[col]
        .astype(str)
        .str.strip()
        .str.lower()
        .fillna("unknown")
    )


# ============================================================
# 5. AGRUPACIONES GEOLÓGICAS
# ============================================================
age_map = {
    "devonian":"paleozoic","carboniferous":"paleozoic","permian":"paleozoic",
    "jurassic":"mesozoic","cretaceous":"mesozoic",
    "paleogene":"cenozoic","miocene":"cenozoic",
    "upper miocene":"cenozoic","lower miocene":"cenozoic",
    "middle miocene":"cenozoic","mio-pliocene":"cenozoic",
    "pliocene":"cenozoic","quaternary":"cenozoic"
}
df["Geologycal_age"] = df["Geologycal_age"].apply(lambda x: age_map.get(x, "unknown"))

def map_rock(rt):
    if any(w in rt for w in ["andesite","basalt","dacite","rhyolite","lava"]):
        return "volcanic"
    if any(w in rt for w in ["tuff","ignim","pyro"]):
        return "pyroclastic"
    if any(w in rt for w in ["granite","granodior","gabbro","diorite","tonalite"]):
        return "plutonic"
    if any(w in rt for w in ["gneiss","amphibolite","granulite"]):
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


# ============================================================
# 6. ELIMINACIÓN DE OUTLIERS
# ============================================================
p_low, p_high = df[target].quantile([0.025, 0.975])
df = df[(df[target] >= p_low) & (df[target] <= p_high)]

if "SUM (no water)" in df.columns:
    df = df[(df["SUM (no water)"] >= 94) & (df["SUM (no water)"] <= 102)]


# ============================================================
# 7. SELECCIÓN DE DATOS ETIQUETADOS Y TEST EXTERNO
# ============================================================
df_labeled = df[df[target].notnull()].reset_index(drop=True)

X = df_labeled[features_base + categorical_cols]
y = df_labeled[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=50, random_state=42
)

print(f"🔧 Muestras de entrenamiento: {len(X_train)}")


# ============================================================
# 8. ONE-HOT ENCODING
# ============================================================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
    ],
    remainder="passthrough"
)

X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc  = preprocessor.transform(X_test)

ohe_features = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols)
num_features = [c for c in X_train.columns if c not in categorical_cols]
feature_names = list(ohe_features) + num_features

X_train = pd.DataFrame(X_train_enc, columns=feature_names)
X_test  = pd.DataFrame(X_test_enc, columns=feature_names)


# ============================================================
# 9. INGENIERÍA DE CARACTERÍSTICAS
# ============================================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()

    for col in df_temp.columns:
        df_temp[col] = pd.to_numeric(df_temp[col], errors="ignore")

    if {"SiO2","Al2O3"}.issubset(df_temp.columns):
        df_temp["SiO2_Al2O3"] = df_temp["SiO2"] * df_temp["Al2O3"]

    if {"Fe2O3","MgO"}.issubset(df_temp.columns):
        df_temp["Fe2O3_MgO"] = df_temp["Fe2O3"] / (df_temp["MgO"] + 1e-6)

    if {"P2O5","SiO2"}.issubset(df_temp.columns):
        df_temp["P2O5_SiO2"] = df_temp["P2O5"] * df_temp["SiO2"]

    for col in base_for_fe:
        if col in df_temp.columns:
            s = pd.to_numeric(df_temp[col], errors="coerce").fillna(0)
            df_temp[f"{col}_log"] = np.log1p(s)
            df_temp[f"{col}_sq"] = s ** 2

    if {"Longitude (X)","Latitude (Y)"}.issubset(df_temp.columns):
        lon = df_temp["Longitude (X)"]
        lat = df_temp["Latitude (Y)"]
        df_temp["Lon_sq"] = lon ** 2
        df_temp["Lat_sq"] = lat ** 2
        df_temp["Lon_Lat_ratio"] = lon / (lat + 1e-6)

    return df_temp

X_train = add_interactions(X_train)
X_test  = add_interactions(X_test)


# ============================================================
# 10. OPTIMIZACIÓN DE HIPERPARÁMETROS (OPTUNA + XGBOOST)
# ============================================================
def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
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

    model = XGBRegressor(**params)

    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmse = []

    for tr, vl in rkf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr], verbose=False)
        pred = model.predict(X_train.iloc[vl])
        rmse.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmse)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=25)

best_params = study.best_params
print("🎯 Mejores parámetros:", best_params)


# ============================================================
# 11. ENTRENAMIENTO FINAL DEL MODELO
# ============================================================
model = XGBRegressor(**best_params)
model.fit(X_train, y_train)


# ============================================================
# 12. EVALUACIÓN SOBRE TEST EXTERNO
# ============================================================
y_pred = model.predict(X_test)

print("\n🧪 RESULTADOS FINALES (XGBoost)")
print(f"R²  : {r2_score(y_test, y_pred):.3f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")


# ============================================================
# 13. GRÁFICO REAL VS PREDICHO
# ============================================================
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.7)
mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Li real")
plt.ylabel("Li predicho")
plt.title("XGBoost – Real vs Predicho")
plt.grid(alpha=0.3)
plt.show()


# ============================================================
# 14. IMPORTANCIA DE VARIABLES
# ============================================================
plt.figure(figsize=(14,8))
imp = pd.Series(model.feature_importances_, index=X_train.columns)
imp.sort_values(ascending=False).head(25).plot(kind="bar")
plt.title("Importancia de Variables – XGBoost")
plt.show()
