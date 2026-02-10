# ==========================================
# 📘 PROYECTO DE TÍTULO - RANDOM FOREST SUPERVISADO (FINAL)
# ==========================================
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

# FUNCIÓN DE LIMPIEZA ROBUSTA PARA VALORES TIPO '<10'
def clean_detection_limits(val):
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("<"):
            try:
                # Retornar la mitad del límite de detección
                return float(val.replace("<", "")) / 2
            except:
                return np.nan
        if val.startswith(">"):  # Caso raro pero posible
             try:
                return float(val.replace(">", ""))
             except:
                return np.nan
    return val

# Aplicar limpieza a todo el DF para simplificar (o solo a numéricas conocidas)
# Se aplica map a todo, luego inferencia de tipos
df = df.applymap(clean_detection_limits)

# Forzar conversión a numérico en columnas que deberían serlo
# (Se hará más adelante explícitamente en feature definitions, pero ayudamos aquí)


# ============================
# 📐 DEFINICIÓN DE FEATURES
# ============================
# Variables numéricas base (óxidos + coordenadas)
base_numeric_features = [
    "SiO2","TiO2","Al2O3","Fe2O3","MnO",
    "MgO","CaO","Na2O","K2O","P2O5",
    "Longitude (X)", "Latitude (Y)"
]

# Trazas NO relacionadas a tierras raras (permitidas como predictores)
# Se excluyen explícitamente: La, Ce, Pr, Nd, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb, Lu, Y (REES) + Co, Ni, Cu
trace_features = [
    "Th_icpms","U_icpms",
    "Rb_icpms","Cs_icpms",
    "Nb_icpms","Ta_icpms",
    "Pb_icpms","Ba_icpms",
    "Sr_icpms","Zr_icpms",
    "V_icpms", "Hf_icpms" # Agregados comunes si existen, si no, pandas manejará errores o se limpian
]

# Filtrar solo las que existan en el DF para evitar KeyErrors
trace_features = [c for c in trace_features if c in df.columns]

# Edad numérica (Ma) — se usa solo si no tiene demasiados NaN
age_col = "Age  (Ma)"
use_age = False
if age_col in df.columns:
    missing_ratio = df[age_col].isna().mean()
    if missing_ratio < 0.5:
        df[age_col] = df[age_col].fillna(df[age_col].median())
        use_age = True

# Armado final de features numéricas básicas
features_base = base_numeric_features + trace_features
if use_age:
    features_base.append(age_col)

# Conjunto reducido para generar interacciones (sin trazas)
base_for_fe = base_numeric_features.copy()
if use_age:
    base_for_fe.append(age_col)

# Categóricas principales (incluyendo contexto tectónico)
categorical_cols = ["Geologycal_age","Sample_type","Rock_type","Arc","Domain"]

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

# Filtro adicional por balance de óxidos (SUM (no water))
if "SUM (no water)" in df_clean.columns:
    df_clean = df_clean[
        (df_clean["SUM (no water)"] >= 94) &
        (df_clean["SUM (no water)"] <= 102)
    ]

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

print(f"\n🔧 Muestras para entrenamiento: {len(X_train)}")
print(f"🔧 Muestras para test: {len(X_test)}\n")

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
# FEATURE ENGINEERING CON VALIDACIÓN QUÍMICA
# ==========================================
def add_interactions(df_temp):
    df_temp = df_temp.copy()
    
    # Asegurar numéricos
    for col in df_temp.columns:
        df_temp[col] = pd.to_numeric(df_temp[col], errors="ignore")

    safe_cols = set(df_temp.columns)

    # 1. Índice de Alcalinidad (Na2O + K2O)
    # -------------------------------------------------------------------------
    # QUÍMICA: Es la base del diagrama TAS (Total Alkali vs Silica).
    # - Distingue entre series alcalinas y sub-alcalinas.
    # - Magmas más evolucionados (donde se concentra el Li) tienden a tener
    #   mayor suma de álcalis. En pegmatitas, el K y Na son fundamentales
    #   para la formación de minerales portadores de Li (ej. espodumena, lepidolita).
    if {"Na2O", "K2O"}.issubset(safe_cols):
        df_temp["Alkali_Sum"] = df_temp["Na2O"] + df_temp["K2O"]

    # 2. Número de Magnesio (Mg#) - Proxy usando % peso oxidos
    # -------------------------------------------------------------------------
    # QUÍMICA: Índice clásico de fraccionamiento cristalino.
    # - Valores altos (>0.7) indican magmas primitivos (cercanos al manto).
    # - Valores bajos (<0.3) indican magmas muy diferenciados (evolucionados).
    # - El Litio es un elemento incompatible que se concentra en las fases finales,
    #   por lo que esperamos correlación negativa: a menor Mg#, mayor probabilidad de Li.
    if {"MgO", "Fe2O3"}.issubset(safe_cols):
        df_temp["Mg_Number"] = df_temp["MgO"] / (df_temp["MgO"] + df_temp["Fe2O3"] + 1e-6)

    # 3. Índice de Saturación de Alúmina (A/CNK) - Proxy usando % peso
    # -------------------------------------------------------------------------
    # QUÍMICA: Determina si la roca es Metaluminosa, Peraluminosa o Percalina.
    # - A/CNK > 1 (Peraluminoso): Exceso de Al sobre Ca+Na+K.
    # - VITAL PARA LITIO: Las pegmatitas tipo LCT (Litio-Cesio-Tantalio) y
    #   granitos tipo S (ricos en Li) son típicamente peraluminosos.
    #   Es el indicador #1 de potencial de litio en granitos.
    if {"Al2O3", "CaO", "Na2O", "K2O"}.issubset(safe_cols):
        df_temp["A_CNK_proxy"] = df_temp["Al2O3"] / (df_temp["CaO"] + df_temp["Na2O"] + df_temp["K2O"] + 1e-6)

    # 4. Índice de Diferenciación básico (K2O / MgO)
    # -------------------------------------------------------------------------
    # QUÍMICA: Ratio de Incompatible (K) vs Compatible (Mg).
    # - Durante la cristalización, el Mg entra en los primeros cristales (olivino, piroxeno)
    #   y se "gasta", mientras el K se queda en el líquido hasta el final.
    # - Un ratio alto es un proxy excelente de cuán "evolucionado" está el fundido,
    #   a menudo funcionando mejor que SiO2 solo para rastrear enriquecimiento de trazas como Li.
    if {"K2O", "MgO"}.issubset(safe_cols):
        df_temp["K_Mg_ratio"] = df_temp["K2O"] / (df_temp["MgO"] + 1e-6)

    return df_temp

X_train = add_interactions(X_train)
X_test = add_interactions(X_test)

features = X_train.columns.tolist()

# ==========================================
# 🧠 OPTUNA TUNING — RANDOM FOREST
# ==========================================
print("\n🔧 OPTIMIZANDO MODELO (Random Forest)...")

def objective(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
        "max_depth": trial.suggest_int("max_depth", 4, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),

        # ↪ OJO: aquí quitamos 'auto' y permitimos None, que sí es válido
        "max_features": trial.suggest_categorical(
            "max_features",
            ["sqrt", "log2", None]
        ),

        "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        "random_state": 42,
        "n_jobs": -1
    }

    model = RandomForestRegressor(**params)

    kf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    rmse_list = []

    for tr, vl in kf.split(X_train):
        model.fit(X_train.iloc[tr], y_train.iloc[tr])
        pred = model.predict(X_train.iloc[vl])
        rmse_list.append(np.sqrt(mean_squared_error(y_train.iloc[vl], pred)))

    return np.mean(rmse_list)



study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)

best_params = study.best_params
print("\n🎯 Mejores parámetros (RF):", best_params)

# ==========================================
# 🚀 ENTRENAMIENTO FINAL — RANDOM FOREST
# ==========================================
model = RandomForestRegressor(**best_params)
model.fit(X_train, y_train)

# ==========================================
# 📈 EVALUACIÓN FINAL
# ==========================================
y_test_pred = model.predict(X_test)

print("\n🧪 RESULTADOS SOBRE TEST EXTERNO (Random Forest)")
print(f"📘 R² Test: {r2_score(y_test, y_test_pred):.3f}")
print(f"📉 RMSE Test: {np.sqrt(mean_squared_error(y_test, y_test_pred)):.3f}")

df_compare = pd.DataFrame({
    "Li_real": y_test,
    "Li_pred": y_test_pred
}).reset_index(drop=True)

print("\n🔍 Primeras comparaciones real vs predicho:")
print(df_compare.head(20))

# ==========================================
# 📊 GRÁFICOS DE VISUALIZACIÓN
# ==========================================
if not os.path.exists("graficos"):
    os.makedirs("graficos")

# Gráfico Real vs Predicho
plt.figure(figsize=(8,8))
plt.scatter(y_test, y_test_pred, alpha=0.7, edgecolor='k')
mn = min(y_test.min(), y_test_pred.min())
mx = max(y_test.max(), y_test_pred.max())
plt.plot([mn, mx], [mn, mx], 'r--')
plt.xlabel("Li Real (Test)")
plt.ylabel("Li Predicho (Test)")
plt.title("Evaluación Final - Random Forest")
plt.grid(alpha=0.3)
plt.savefig("Prediccion_litio/graficos/real vs predicho_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


print("\n✅ Gráfico 'Real vs Predicho' guardado")

# ==========================================
# 📊 IMPORTANCIA DE VARIABLES
# ==========================================

plt.figure(figsize=(14,8))
importances = pd.Series(model.feature_importances_, index=X_train.columns)
importances.sort_values(ascending=False).head(25).plot(kind="bar")
plt.title("Importancia de Variables - Random Forest Final")
plt.savefig("Prediccion_litio/graficos/importancia_variables_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


print("✅ Gráfico 'Importancia de Variables' guardado")

# ==========================================
# 🌍 MAPA ESPACIAL – RANDOM FOREST
# ==========================================
plt.figure(figsize=(8,6))
plt.scatter(X_train["Longitude (X)"], X_train["Latitude (Y)"],
            c="blue", label="Training", alpha=0.6)
plt.scatter(X_test["Longitude (X)"], X_test["Latitude (Y)"],
            c="red", label="Testing", alpha=0.8)
plt.xlabel("Longitude (X)")
plt.ylabel("Latitude (Y)")
plt.title("Distribución espacial - Train vs Test (Random Forest)")
plt.legend()
plt.grid(True)
plt.savefig("Prediccion_litio/graficos/distribucion_espacial_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()


print("✅ Gráfico 'Distribución Espacial' guardado")

# 4. Matriz de Correlación
# Filtramos columnas numéricas para que el gráfico sea legible (opcional, pero recomendado)
# En este caso usaremos todas las de X_train, pero aumentando el tamaño de la figura si son muchas
plt.figure(figsize=(12, 10))
corr = X_train.corr()
cax = plt.matshow(corr, fignum=1, cmap='coolwarm')
plt.colorbar(cax)
# Nombres en ejes con rotación
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features (RF)", pad=20)
plt.tight_layout()
plt.savefig("Prediccion_litio/graficos/correlacion_matrix_RF.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

print("✅ Gráfico 'Matriz de Correlación' guardado")

