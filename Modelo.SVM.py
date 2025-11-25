# ==========================================
# 📘 PROYECTO DE TÍTULO - MODELO SVR (SVM REGRESSOR)
# ==========================================

import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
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
# ETIQUETADOS
# ==========================================
df_labeled = df_clean[df_clean[target].notnull()].reset_index(drop=True)

# ==========================================
# RESERVA TEST EXTERNO
# ==========================================
X_full = df_labeled[features_base + categorical_cols].copy()
y_full = df_labeled[target].copy()

# ==========================================
# FEATURE INTERACTIONS
# ==========================================
def add_interactions_df(df_temp):
    df_temp = df_temp.copy()
    df_temp["SiO2_Al2O3"]   = df_temp["SiO2"] * df_temp["Al2O3"]
    df_temp["Fe2O3_MgO"]    = df_temp["Fe2O3"] / (df_temp["MgO"] + 1e-6)
    df_temp["P2O5_SiO2"]    = df_temp["P2O5"] * df_temp["SiO2"]
    return df_temp

X_full = add_interactions_df(X_full)

interaction_cols = ["SiO2_Al2O3","Fe2O3_MgO","P2O5_SiO2"]

X_train, X_test, y_train, y_test = train_test_split(
    X_full, y_full, test_size=50, random_state=42
)

print(f"🔧 Muestras de entrenamiento: {len(X_train)}")

# ==========================================
# PIPELINE: IMPUTER + OHE + SCALER
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols),

        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), features_base + interaction_cols)
    ],
    remainder="drop"
)

# ==========================================
# OPTUNA PARA SVR
# ==========================================
print("\n🔧 Optimizando modelo SVR...")

def objective(trial):
    C = trial.suggest_float("C", 0.5, 50)
    epsilon = trial.suggest_float("epsilon", 0.01, 2)
    gamma = trial.suggest_float("gamma", 1e-4, 1e-1, log=True)

    svr = SVR(kernel="rbf", C=C, epsilon=epsilon, gamma=gamma)

    pipe = Pipeline([
        ("pre", preprocessor),
        ("svr", svr)
    ])

    kf = RepeatedKFold(n_splits=3, n_repeats=2, random_state=42)
    rmse = []

    for tr, vl in kf.split(X_train):
        pipe.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = pipe.predict(X_train.iloc[vl])
        rmse.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmse)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=40)

best_params = study.best_params
print("\n🎯 Mejores parámetros encontrados:", best_params)

# ==========================================
# ENTRENAMIENTO FINAL
# ==========================================
model = Pipeline([
    ("pre", preprocessor),
    ("svr", SVR(kernel="rbf", **best_params))
])

model.fit(X_train, y_train)

# ==========================================
# EVALUACIÓN DEL MODELO
# ==========================================
y_pred = model.predict(X_test)

print("\n🧪 RESULTADOS SOBRE TEST EXTERNO")
print(f"📘 R² Test: {r2_score(y_test, y_pred):.3f}")
print(f"📉 RMSE Test: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

# Comparación real vs predicho
df_compare = pd.DataFrame({
    "Actual": y_test.reset_index(drop=True),
    "Predicted": pd.Series(y_pred).round(4)
})
print("\nValores reales vs predichos:")
print(df_compare.head(20).to_string(index=False))

# Crear carpeta si no existe
os.makedirs("graficos", exist_ok=True)

# Gráfico Real vs Predicho
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor='k')
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
plt.plot([mn, mx], [mn, mx], 'r--')
plt.xlabel("Li Real (Test)")
plt.ylabel("Li Predicho (Test)")
plt.title("Evaluación Final - SVR")
plt.grid(alpha=0.3)
plt.savefig("graficos/real vs predicho_SVM.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================================
# 📊 IMPORTANCIA DE VARIABLES
# ==========================================

from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)
importances = pd.Series(result.importances_mean, index=X_train.columns)

plt.figure(figsize=(14,8))
importances.sort_values(ascending=False).head(25).plot(kind="bar")
plt.title("Importancia de Variables - SVR (Permutation Importance)")
plt.savefig("graficos/importancia_variables_SVM.png", dpi=300, bbox_inches="tight")
plt.close() 

# ==========================================
# 🌍 MAPA ESPACIAL – SVM
# ==========================================
plt.figure(figsize=(8,6))
plt.scatter(X_train["Longitude (X)"], X_train["Latitude (Y)"],
            c="blue", label="Training", alpha=0.6)
plt.scatter(X_test["Longitude (X)"], X_test["Latitude (Y)"],
            c="red", label="Testing", alpha=0.8)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial - Train vs Test (SVM)")
plt.legend()
plt.grid(True)
plt.savefig("graficos/distribucion_espacial_SVM.png", dpi=300, bbox_inches="tight")
plt.close()

