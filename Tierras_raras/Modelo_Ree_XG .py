import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import optuna
import warnings
warnings.filterwarnings("ignore")

from xgboost import XGBRegressor

# ==========================================
# 🧩 CARGA DE DATOS
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

# ------------------------------------------
# Limpieza de límites de detección (<, >)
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
df = df[df[target] > 0]
df[target] = np.log10(df[target] + 1e-6)

# ==========================================
# 📐 VARIABLES NUMÉRICAS
# ==========================================
numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)","Latitude (Y)"
]

# Edad numérica opcional
age_col = "Age  (Ma)"
if age_col in df.columns and df[age_col].isna().mean() < 0.5:
    df[age_col] = df[age_col].fillna(df[age_col].median())
    numeric_features.append(age_col)

# ==========================================
# 🧱 VARIABLES CATEGÓRICAS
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
# 🧪 CONTROL DE CALIDAD
# ==========================================
if "SUM (no water)" in df.columns:
    df = df[(df["SUM (no water)"] >= 94) & (df["SUM (no water)"] <= 102)]

# ==========================================
# 🟧 TRAIN / TEST
# ==========================================
X = df[numeric_features + categorical_cols].copy()
y = df[target].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=257, random_state=42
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

X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc  = preprocessor.transform(X_test)

ohe_features = preprocessor.named_transformers_["cat"] \
    .get_feature_names_out(categorical_cols)

num_features = [c for c in X_train.columns if c not in categorical_cols]
feature_names = list(ohe_features) + num_features

X_train = pd.DataFrame(X_train_enc, columns=feature_names)
X_test  = pd.DataFrame(X_test_enc,  columns=feature_names)

# ==========================================
# 🧠 OPTUNA — XGBOOST
# ==========================================
def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0),
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "random_state": 42,
        "n_jobs": -1
    }

    model = XGBRegressor(**params)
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
model = XGBRegressor(**study.best_params)
model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN
# ==========================================
y_pred = model.predict(X_test)

print(f"📘 R² Test: {r2_score(y_test, y_pred):.3f}")
print(f"📉 RMSE Test (log sum_ree): {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

# ==========================================
# 📊 GRÁFICOS DE VISUALIZACIÓN — XGBOOST
# ==========================================
import os

output_dir = "Tierras_raras/graficos"
os.makedirs(output_dir, exist_ok=True)

# ==========================================
# 1️⃣ Real vs Predicho
# ==========================================
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor="k")
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
plt.plot([mn, mx], [mn, mx], "r--")

plt.xlabel("log10(sum_ree) Observado (Test)")
plt.ylabel("log10(sum_ree) Predicho (Test)")
plt.title("Evaluación Final – XGBoost")
plt.grid(alpha=0.3)

plt.savefig(
    f"{output_dir}/real_vs_predicho_XGB.png",
    dpi=300, bbox_inches="tight"
)
plt.show()
plt.close()

print("✅ Gráfico 'Real vs Predicho' (XGBoost) guardado")

# ==========================================
# 2️⃣ Importancia de Variables
# ==========================================
plt.figure(figsize=(14,8))

importances = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

importances.head(25).plot(kind="bar")

plt.title("Importancia de Variables – XGBoost")
plt.ylabel("Importancia (gain normalizado)")
plt.tight_layout()

plt.savefig(
    f"{output_dir}/importancia_variables_XGB.png",
    dpi=300, bbox_inches="tight"
)
plt.show()
plt.close()

print("✅ Gráfico 'Importancia de Variables' (XGBoost) guardado")

# ==========================================
# 3️⃣ Distribución Espacial Train / Test
# ==========================================
plt.figure(figsize=(8,6))

plt.scatter(
    X_train["Longitude (X)"], X_train["Latitude (Y)"],
    c="blue", label="Training", alpha=0.6
)
plt.scatter(
    X_test["Longitude (X)"], X_test["Latitude (Y)"],
    c="red", label="Testing", alpha=0.8
)

plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución Espacial – Train vs Test (XGBoost)")
plt.legend()
plt.grid(True)

plt.savefig(
    f"{output_dir}/distribucion_espacial_XGB.png",
    dpi=300, bbox_inches="tight"
)
plt.show()
plt.close()

print("✅ Gráfico 'Distribución Espacial' (XGBoost) guardado")

# ==========================================
# 4️⃣ Matriz de Correlación (Features)
# ==========================================
plt.figure(figsize=(12,10))

corr = X_train.corr()
cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)

plt.xticks(
    range(len(corr.columns)),
    corr.columns, rotation=90, fontsize=8
)
plt.yticks(
    range(len(corr.columns)),
    corr.columns, fontsize=8
)

plt.title("Matriz de Correlación – Features (XGBoost)", pad=20)
plt.tight_layout()

plt.savefig(
    f"{output_dir}/correlacion_matrix_XGB.png",
    dpi=300, bbox_inches="tight"
)
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' (XGBoost) guardado")
