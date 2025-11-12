import pandas as pd
import numpy as np
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import QuantileTransformer
import optuna
import warnings
warnings.filterwarnings("ignore")

# ==========================================
# 🧩 CARGA Y DEFINICIÓN DE VARIABLES
# ==========================================
df = pd.read_excel("base-de-datos.xlsx")

features = ["SiO2", "Na2O", "K2O"]
target = "Li_icpms"
id_col = "Sample"

df = df.dropna(subset=features, how='any')

df_labeled = df[df[target].notnull()]
df_unlabeled = df[df[target].isnull()]

X_labeled = df_labeled[features].copy()
y_labeled = df_labeled[target].copy()
X_unlabeled = df_unlabeled[features].copy()

# ==========================================
# ➕ CREACIÓN DE VARIABLES DE INTERACCIÓN
# ==========================================
print("\n====================================")
print("➕ CREACIÓN DE VARIABLES DE INTERACCIÓN (potencias y log)")
print("====================================")

def add_interactions(df_temp):
    df_temp["SiO2_Na2O"] = df_temp["SiO2"] * df_temp["Na2O"]
    df_temp["Na2O_K2O"] = df_temp["Na2O"] * df_temp["K2O"]
    df_temp["SiO2_K2O"] = df_temp["SiO2"] * df_temp["K2O"]
    df_temp["Na2O_sq"] = df_temp["Na2O"] ** 2
    df_temp["K2O_log"] = np.log1p(df_temp["K2O"])
    df_temp["SiO2_log"] = np.log1p(df_temp["SiO2"])
    return df_temp

X_labeled = add_interactions(X_labeled)
X_unlabeled = add_interactions(X_unlabeled)

features = X_labeled.columns.tolist()
print(f"✅ Variables finales utilizadas: {features}")

# ==========================================
# ⚖️ NORMALIZACIÓN (QuantileTransformer)
# ==========================================
print("\n====================================")
print("⚖️ NORMALIZACIÓN DE VARIABLES GEOQUÍMICAS")
print("====================================")

scaler = QuantileTransformer(output_distribution="normal", random_state=42)
X_labeled = pd.DataFrame(scaler.fit_transform(X_labeled), columns=features, index=X_labeled.index)
X_unlabeled = pd.DataFrame(scaler.transform(X_unlabeled), columns=features, index=X_unlabeled.index)
print("✅ Normalización completada con QuantileTransformer (distribución normal).")