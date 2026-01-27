import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer

import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

# ------------------------------------------
# Limpieza de límites de detección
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
df = df[df[target].notnull()]
df[target] = np.log10(df[target] + 1e-6)

# ==========================================
# 📐 FEATURES NUMÉRICOS
# ==========================================
numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)","Latitude (Y)"
]

age_col = "Age  (Ma)"
if age_col in df.columns and df[age_col].isna().mean() < 0.5:
    numeric_features.append(age_col)

# ==========================================
# 🧱 CATEGÓRICAS
# ==========================================
categorical_cols = ["Geologycal_age", "Domain"]

for col in categorical_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()
    df[col] = df[col].fillna("unknown")

age_map = {
    "devonian":"paleozoic","carboniferous":"paleozoic","permian":"paleozoic",
    "jurassic":"mesozoic","cretaceous":"mesozoic",
    "paleogene":"cenozoic","miocene":"cenozoic",
    "pliocene":"cenozoic","quaternary":"cenozoic"
}
df["Geologycal_age"] = df["Geologycal_age"].apply(
    lambda x: age_map.get(x, "unknown")
)

# ==========================================
# 🧪 CONTROL DE CALIDAD GEOQUÍMICA
# ==========================================
if "SUM (no water)" in df.columns:
    df = df[
        (df["SUM (no water)"] >= 94) &
        (df["SUM (no water)"] <= 102)
    ]

# ==========================================
# 🟧 TRAIN / TEST
# ==========================================
X = df[numeric_features + categorical_cols]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=50, random_state=42
)

print(f"\n🔧 Muestras para entrenamiento: {len(X_train)}")

# ==========================================
# 🔧 PREPROCESSING
# ==========================================
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

# ==========================================
# 🧠 OPTUNA — SVR
# ==========================================
def objective(trial):

    params = {
        "C": trial.suggest_float("C", 1, 100, log=True),
        "epsilon": trial.suggest_float("epsilon", 0.01, 0.5),
        "gamma": trial.suggest_float("gamma", 0.001, 0.5, log=True),
        "kernel": "rbf"
    }

    model = Pipeline([
        ("prep", preprocessor),
        ("svr", SVR(**params))
    ])

    rkf = RepeatedKFold(
        n_splits=5,
        n_repeats=3,
        random_state=42
    )

    rmses = []
    for tr, vl in rkf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmses.append(
            np.sqrt(mean_squared_error(y_train.iloc[vl], pred))
        )

    return np.mean(rmses)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = Pipeline([
    ("prep", preprocessor),
    ("svr", SVR(**study.best_params))
])

model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN
# ==========================================
y_pred = model.predict(X_test)

print(f"📘 R² Test: {r2_score(y_test, y_pred):.3f}")
print(f"📉 RMSE Test (log sum_ree): {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

# ==========================================
# 📊 GRÁFICOS
# ==========================================
os.makedirs("Tierras_raras/graficos", exist_ok=True)

# ------------------------------------------
# 1️⃣ Real vs Predicho
# ------------------------------------------
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("sum_ree Real (Test)")
plt.ylabel("sum_ree Predicho (Test)")
plt.title("Evaluación Final - SVM")
plt.grid(alpha=0.3)
plt.savefig(
    "Tierras_raras/graficos/real_vs_predicho_SVM (con 0).png",
    dpi=300, bbox_inches="tight"
)
plt.show()
plt.close()

# ------------------------------------------
# 2️⃣ Importancia de variables (Permutation)
# ------------------------------------------
r = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=42,
    n_jobs=1   # ← evita bug joblib en Windows
)

importances = pd.Series(
    r.importances_mean,
    index=X_test.columns
)

plt.figure(figsize=(14,8))
importances.sort_values(ascending=False).plot(kind="bar")
plt.ylabel("Decrease in R²")
plt.title("Importancia de Variables - SVM (Permutation)")
plt.tight_layout()
plt.savefig(
    "Tierras_raras/graficos/importancia_variables_SVM (con 0).png",
    dpi=300
)
plt.show()
plt.close()

# ------------------------------------------
# 3️⃣ Distribución espacial
# ------------------------------------------
plt.figure(figsize=(8,6))
plt.scatter(
    X_train["Longitude (X)"], X_train["Latitude (Y)"],
    c="blue", alpha=0.6, label="Training"
)
plt.scatter(
    X_test["Longitude (X)"], X_test["Latitude (Y)"],
    c="red", alpha=0.8, label="Testing"
)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial - Train vs Test (SVM)")
plt.legend()
plt.grid(True)
plt.savefig(
    "Tierras_raras/graficos/distribucion_espacial_SVM (con 0).png",
    dpi=300, bbox_inches="tight"
)
plt.show()
plt.close()

# ==========================================
# 📊 MATRIZ DE CORRELACIÓN
# ==========================================

# Seleccionamos solo variables numéricas originales
corr_features = numeric_features.copy()

plt.figure(figsize=(12, 10))
corr = X_train[corr_features].corr()

cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90,
    fontsize=8
)
plt.yticks(
    range(len(corr.columns)),
    corr.columns,
    fontsize=8
)

plt.title(
    "Matriz de Correlación - Variables Numéricas (SVM)",
    pad=20
)

plt.tight_layout()
plt.savefig(
    "Tierras_raras/graficos/correlacion_matrix_SVM (con 0).png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")
