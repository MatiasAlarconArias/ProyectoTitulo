# ==========================================
# 📘 PROYECTO DE TÍTULO - XGBOOST SUPERVISADO + FASE 2 SEMI-SUPERVISADA
# ==========================================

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
# 🧼 NORMALIZACIÓN CATEGÓRICAS
# ==========================================
for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()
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
# DIVISIÓN ENTRE ETIQUETADOS Y NO ETIQUETADOS
# ==========================================
df_labeled = df_clean[df_clean[target].notnull()].reset_index(drop=True)
df_unlabeled = df_clean[df_clean[target].isnull()].reset_index(drop=True)

# ==========================================
# RESERVA DE TEST EXTERNO
# ==========================================
X_full = df_labeled[features_base + categorical_cols].copy()
y_full = df_labeled[target].copy()

X_train_raw, X_test_raw, y_train_raw, y_test = train_test_split(
    X_full, y_full, test_size=50, random_state=42
)

# ==========================================
# ONE-HOT ENCODER
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
    ],
    remainder="passthrough"
)
preprocessor.fit(X_train_raw)

def encode(df):
    arr = preprocessor.transform(df)
    ohe = preprocessor.named_transformers_["cat"].get_feature_names_out(categorical_cols)
    num = [c for c in df.columns if c not in categorical_cols]
    return pd.DataFrame(arr, columns=list(ohe) + num)

X_train = encode(X_train_raw)
X_test = encode(X_test_raw)

# ==========================================
# FEATURE ENGINEERING
# ==========================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()

    df_temp["SiO2_Al2O3"] = df_temp["SiO2"] * df_temp["Al2O3"]
    df_temp["Fe2O3_MgO"] = df_temp["Fe2O3"] / (df_temp["MgO"] + 1e-6)
    df_temp["P2O5_SiO2"] = df_temp["P2O5"] * df_temp["SiO2"]

    for col in features_base:
        df_temp[f"{col}_log"] = np.log1p(df_temp[col])
        df_temp[f"{col}_sq"] = df_temp[col] ** 2

    df_temp["Lon_sq"] = df_temp["Longitude (X)"] ** 2
    df_temp["Lat_sq"] = df_temp["Latitude (Y)"] ** 2
    df_temp["Lon_Lat_ratio"] = df_temp["Longitude (X)"] / (df_temp["Latitude (Y)"] + 1e-6)

    return df_temp

X_train = add_interactions(X_train)
X_test = add_interactions(X_test)

# ==========================================
# OPTUNA – TUNING
# ==========================================
def objective(trial):
    params = {
        "objective": "reg:squarederror",
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.10),
        "n_estimators": trial.suggest_int("n_estimators", 600, 2000),
        "subsample": trial.suggest_float("subsample", 0.7, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "random_state": 42
    }

    model = XGBRegressor(**params)
    kf = RepeatedKFold(n_splits=3, n_repeats=2, random_state=42)
    scores = []

    for tr, vl in kf.split(X_train):
        model.fit(X_train.iloc[tr], y_train_raw.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        scores.append(np.sqrt(mean_squared_error(y_train_raw.iloc[vl], pred)))

    return np.mean(scores)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=25)
best_params = study.best_params

# ==========================================
# FUNCION BASE DE MODELO
# ==========================================
def train_model(X, y):
    model = XGBRegressor(**best_params)
    model.fit(X, y)
    return model

# ==========================================
# 🟩 FASE 1: ENTRENAMIENTO SUPERVISADO
# ==========================================
model_f1 = train_model(X_train, y_train_raw)

# ===============================
# 📊 MÉTRICAS FASE 1 (SUPERVISADO)
# ===============================
y_test_pred_f1 = model_f1.predict(X_test)

r2_f1 = r2_score(y_test, y_test_pred_f1)
rmse_f1 = np.sqrt(mean_squared_error(y_test, y_test_pred_f1))

print("\n===== RESULTADOS FASE 1 (SUPERVISADO) =====")
print(f"R² Fase 1: {r2_f1:.3f}")
print(f"RMSE Fase 1: {rmse_f1:.3f}")

# ==========================================
# 🟣 FASE 2: SEMI-SUPERVISADA CONTROLADA
# ==========================================
df_un = df_unlabeled.copy()

if len(df_un) > 0:

    X_un_raw = df_un[features_base + categorical_cols]
    X_un = encode(X_un_raw)
    X_un = add_interactions(X_un)

    max_iter = 10
    for it in range(max_iter):

        preds = model_f1.predict(X_un)

        # Selección de pseudolabels confiables
        p20, p80 = np.percentile(preds, [20, 80])

        mask_conf = (preds >= p20) & (preds <= p80)

        selected_idx = np.where(mask_conf)[0]

        if len(selected_idx) == 0:
            break

        # Limitar a máximo 50 por iteración
        selected_idx = selected_idx[:50]

        # Crear pseudolabels
        new_X = X_un.iloc[selected_idx]
        new_y = preds[selected_idx]

        # Agregar a los datos de entrenamiento
        X_train = pd.concat([X_train, new_X], ignore_index=True)
        y_train_raw = pd.concat([y_train_raw, pd.Series(new_y)], ignore_index=True)

        # Eliminar los utilizados
        X_un = X_un.drop(selected_idx)
        X_un.reset_index(drop=True, inplace=True)

        # Re-entrenar desde cero
        model_f1 = train_model(X_train, y_train_raw)

        print(f"Iteración Fase 2: {it+1} | Nuevas muestras añadidas: {len(new_X)}")

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model_final = train_model(X_train, y_train_raw)


# ==========================================
# 📈 EVALUACIÓN CON TEST EXTERNO
# ==========================================
y_test_pred = model_final.predict(X_test)

# ===============================
# 📊 MÉTRICAS FASE 2 (SEMI-SUPERVISADO)
# ===============================
r2_f2 = r2_score(y_test, y_test_pred)
rmse_f2 = np.sqrt(mean_squared_error(y_test, y_test_pred))

print("\n===== RESULTADOS FASE 2 (SEMI-SUPERVISADO) =====")
print(f"R² Fase 2: {r2_f2:.3f}")
print(f"RMSE Fase 2: {rmse_f2:.3f}")

# ===============================
# 📊 COMPARACIÓN FASE 1 VS FASE 2
# ===============================
print("\n==============================================")
print("🔎 COMPARACIÓN ENTRE FASE 1 Y FASE 2")
print("==============================================")

df_compare_results = pd.DataFrame({
    "Métrica": ["R²", "RMSE"],
    "Fase 1 (Supervisado)": [round(r2_f1,3), round(rmse_f1,3)],
    "Fase 2 (Semi-Supervisado)": [round(r2_f2,3), round(rmse_f2,3)]
})

print(df_compare_results.to_string(index=False))
print("==============================================")
print("\n===== VALORES REALES VS PREDICHOS (FASE 2) =====")


df_compare = pd.DataFrame({
    "Actual": y_test.reset_index(drop=True),
    "Predicted": pd.Series(y_test_pred).round(4)
})
print(df_compare.head(20).to_string(index=False))

# ==========================================
# 📊 IMPORTANCIA VARIABLES
# ==========================================
plt.figure(figsize=(14,8))
plot_importance(model_final, max_num_features=25)
plt.title("Importancia de Variables - Modelo Final (Con Fase 2)")
plt.show()
