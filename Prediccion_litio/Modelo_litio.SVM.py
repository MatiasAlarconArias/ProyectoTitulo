# ==========================================
# 📘 PROYECTO DE TÍTULO - SVM (SVR) SUPERVISADO
# ==========================================

import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedKFold, train_test_split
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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=50, random_state=42
)

print(f"\n🔧 Muestras para entrenamiento: {len(X_train)}")
print(f"🔧 Muestras para test: {len(X_test)}\n")

# ==========================================
# 🔤 ONE-HOT + SCALING
# ==========================================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
    ],
    remainder="passthrough"
)

X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc  = preprocessor.transform(X_test)

feature_names = (
    list(preprocessor.named_transformers_["cat"]
    .get_feature_names_out(categorical_cols))
    + [c for c in X_train.columns if c not in categorical_cols]
)

X_train = pd.DataFrame(X_train_enc, columns=feature_names)
X_test  = pd.DataFrame(X_test_enc, columns=feature_names)

# ==========================================
# 🧽 IMPUTACIÓN DE NaN (OBLIGATORIA PARA SVM)
# ==========================================
imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X_test.columns
)


# ==========================================
# ⚗️ FEATURE ENGINEERING QUÍMICO
# ==========================================
def add_interactions(df):
    df = df.copy()
    if {"Na2O","K2O"}.issubset(df.columns):
        df["Alkali_Sum"] = df["Na2O"] + df["K2O"]
    if {"MgO","Fe2O3"}.issubset(df.columns):
        df["Mg_Number"] = df["MgO"] / (df["MgO"] + df["Fe2O3"] + 1e-6)
    if {"Al2O3","CaO","Na2O","K2O"}.issubset(df.columns):
        df["A_CNK_proxy"] = df["Al2O3"] / (df["CaO"] + df["Na2O"] + df["K2O"] + 1e-6)
    if {"K2O","MgO"}.issubset(df.columns):
        df["K_Mg_ratio"] = df["K2O"] / (df["MgO"] + 1e-6)
    return df

X_train = add_interactions(X_train)
X_test  = add_interactions(X_test)

# ==========================================
# 🔎 ESCALADO (OBLIGATORIO PARA SVM)
# ==========================================
# Guardamos copias sin escalar para el gráfico espacial
X_train_raw = X_train.copy()
X_test_raw  = X_test.copy()

scaler = StandardScaler()
# Obtenemos arrays de vuelta
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# Reconstituimos DataFrames para mantener nombres de columnas (útil para importancia)
X_train = pd.DataFrame(X_train, columns=X_train_raw.columns)
X_test  = pd.DataFrame(X_test, columns=X_test_raw.columns)

# ==========================================
# 🧠 OPTUNA — SVM (SVR)
# ==========================================
print("\n🔧 OPTIMIZANDO MODELO (SVM)...")

def objective(trial):
    params = {
        "C": trial.suggest_float("C", 1e-2, 1e3, log=True),
        "epsilon": trial.suggest_float("epsilon", 1e-3, 1.0, log=True),
        "gamma": trial.suggest_float("gamma", 1e-4, 1.0, log=True),
        "kernel": "rbf"
    }

    model = SVR(**params)

    kf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmse = []

    for tr, vl in kf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmse.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmse)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

best_params = study.best_params
print("\n🎯 Mejores parámetros (SVM):", best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL
# ==========================================
model = SVR(**best_params)
model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN FINAL
# ==========================================
y_pred = model.predict(X_test)

print("\n🧪 RESULTADOS TEST EXTERNO (SVM)")
print(f"📘 R² Test: {r2_score(y_test, y_pred):.3f}")
print(f"📉 RMSE Test: {np.sqrt(mean_squared_error(y_test, y_pred)):.3f}")

df_compare = pd.DataFrame({
    "Li_real": y_test.values,
    "Li_pred": y_pred
})

print("\n🔍 Comparación real vs predicho:")
print(df_compare.head(20))

# ==========================================
# 📊 GRÁFICOS DE VISUALIZACIÓN
# ==========================================
if not os.path.exists("graficos"):
    os.makedirs("graficos")

# 1. Real vs Predicho
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_pred, alpha=0.7, edgecolor='k')
mn = min(y_test.min(), y_pred.min())
mx = max(y_test.max(), y_pred.max())
plt.plot([mn, mx], [mn, mx], 'r--')
plt.xlabel("Li Real (Test)")
plt.ylabel("Li Predicho (Test)")
plt.title("Evaluación Final - SVM (SVR)")
plt.grid(alpha=0.3)
plt.savefig("Prediccion_litio/graficos/Li_real_vs_predicho_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("\n✅ Gráfico 'Real vs Predicho' guardado")

# 2. Importancia de Variables (Permutation Importance)
# SVM con kernel RBF no tiene feature_importances_ nativo.
print("⏳ Calculando Permutation Importance (puede demorar)...")
perm_importance = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)

sorted_idx = perm_importance.importances_mean.argsort()[::-1]
# Top 25
top_25_idx = sorted_idx[:25]

plt.figure(figsize=(14,8))
plt.bar(range(len(top_25_idx)), perm_importance.importances_mean[top_25_idx], align='center')
plt.xticks(range(len(top_25_idx)), X_test.columns[top_25_idx], rotation=90)
plt.title("Permutation Importance - SVM (Top 25)")
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/Li_importancia_variables_SVM.png", dpi=300)
plt.show()
plt.close()

print("✅ Gráfico 'Importancia de Variables' guardado")

# 3. Mapa Espacial (Usando datos NO escalados)
# Necesitamos Longitude (X) y Latitude (Y). Verificamos si existen en las columnas.
if "Longitude (X)" in X_train_raw.columns and "Latitude (Y)" in X_train_raw.columns:
    plt.figure(figsize=(8,6))
    plt.scatter(X_train_raw["Longitude (X)"], X_train_raw["Latitude (Y)"],
                c="blue", label="Training", alpha=0.6)
    plt.scatter(X_test_raw["Longitude (X)"], X_test_raw["Latitude (Y)"],
                c="red", label="Testing", alpha=0.8)
    plt.xlabel("Longitude (X)")
    plt.ylabel("Latitude (Y)")
    plt.title("Distribución espacial - Train vs Test (SVM)")
    plt.legend()
    plt.grid(True)
    plt.savefig("Prediccion_litio/graficos/Li_distribucion_espacial_SVM.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    print("✅ Gráfico 'Distribución Espacial' guardado")

else:
    print("⚠️ No se encontraron columnas de latitud/longitud para el mapa espacial.")

# 4. Matriz de Correlación
plt.figure(figsize=(12, 10))
# X_train es un DataFrame (lo convertimos anteriormente), así que .corr() funciona
corr = X_train.corr()
cax = plt.matshow(corr, fignum=1, cmap='coolwarm')
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (SVM)", pad=20)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/Li_correlacion_matrix_SVM.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")

