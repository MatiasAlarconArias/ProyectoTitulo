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

print(f"🔧 Muestras entrenamiento: {len(X_train)}")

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
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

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
        model.fit(X_train[tr], y_train.iloc[tr])
        pred = model.predict(X_train[vl])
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
