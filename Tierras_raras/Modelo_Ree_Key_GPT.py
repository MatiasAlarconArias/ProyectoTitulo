# ==========================================
# 📘 PROYECTO DE TÍTULO – GPT COMO MODELO (REE)
# Adaptado desde Modelo_litio_Key_GPT.py usando el contexto de Modelo_Ree_XG.py
# ==========================================

import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from openai import OpenAI
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ==========================================
# CONFIGURACIÓN
# ==========================================
load_dotenv()
client = OpenAI()

ARCHIVO_EXCEL = "base-de-datos.xlsx"
TARGET = "sum_ree"

# Para pruebas baratas, dejar 5 o 10.
# Para replicar el test externo completo del XGBoost REE, usar 250.
N_TEST_GPT = 50
TEST_SIZE = 250

# Modelo GPT para pruebas.
# Puedes cambiar a "gpt-4.1-mini", "gpt-5-mini" o el modelo que tengas habilitado.
MODELO_GPT = "gpt-5"
MAX_INTENTOS_GPT = 3
MAX_OUTPUT_TOKENS_GPT = 2000
REASONING_EFFORT_GPT = "low"

# Si quieres que el target se calcule siempre desde las columnas originales,
# deja esto en True. Es lo más defendible para tesis porque asegura definición uniforme.
RECALCULAR_SUM_REE = True

# Carpetas de salida
OUT_DIR = "Tierras_raras/GPT_REE"
GRAF_DIR = "Tierras_raras/GPT_REE/graficos"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(GRAF_DIR, exist_ok=True)

# ==========================================
# CARGA DE DATOS
# ==========================================
df = pd.read_excel(ARCHIVO_EXCEL)

# Guardar índice original para identificar la muestra
if "id_fila_original" not in df.columns:
    df["id_fila_original"] = df.index

# ==========================================
# LIMPIEZA DE LÍMITES DE DETECCIÓN
# ==========================================
def clean_detection_limits(val):
    """Convierte '<x' en x/2 y '>x' en x para valores ICP-MS/geoquímicos."""
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("<"):
            try:
                return float(val.replace("<", "")) / 2
            except Exception:
                return np.nan
        if val.startswith(">"):
            try:
                return float(val.replace(">", ""))
            except Exception:
                return np.nan
    return val

df = df.applymap(clean_detection_limits)

# ==========================================
# 🎯 VARIABLE OBJETIVO – sum_ree
# ==========================================
# Definición usada en el proyecto: estas columnas forman directamente el target.
# Por eso NO se usan como predictores para evitar data leakage.
ree_target_components = [
    "Co_icpms", "Ni_icpms", "Cu_icpms",
    "La_icpms", "Ce_icpms", "Pr_icpms", "Nd_icpms",
    "Sm_icpms", "Eu_icpms", "Gd_icpms", "Tb_icpms",
    "Dy_icpms", "Ho_icpms", "Er_icpms", "Tm_icpms",
    "Yb_icpms", "Lu_icpms"
]

existing_target_components = [c for c in ree_target_components if c in df.columns]

if RECALCULAR_SUM_REE:
    if len(existing_target_components) == 0:
        raise ValueError(
            "No se encontraron columnas ICP-MS para calcular sum_ree. "
            "Revisa los nombres de columnas en el Excel."
        )

    for c in existing_target_components:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Si falta algún componente en una fila, queda NaN para no inventar el target.
    df[TARGET] = df[existing_target_components].sum(axis=1, min_count=len(existing_target_components))

elif TARGET not in df.columns:
    raise ValueError(
        f"No existe la columna {TARGET}. Activa RECALCULAR_SUM_REE=True "
        "o crea la columna en el Excel."
    )

# Filtrar target válido
df = df[df[TARGET].notnull()].copy()
df = df[df[TARGET] > 0].copy()

# Guardamos target en ppm antes del log para reportes finales.
df["sum_ree_ppm_original"] = df[TARGET].copy()

# Transformación logarítmica igual al modelo XGBoost REE
df[TARGET] = np.log10(df[TARGET] + 1e-6)

# ==========================================
# 📐 VARIABLES PREDICTORAS – CONTEXTO MODELO_REE_XG
# ==========================================
base_numeric_features = [
    "SiO2", "TiO2", "Al2O3", "Fe2O3", "MnO",
    "MgO", "CaO", "Na2O", "K2O", "P2O5",
    "Longitude (X)", "Latitude (Y)"
]

# Edad opcional, igual que en XGBoost REE
age_col = "Age  (Ma)"
if age_col in df.columns and df[age_col].isna().mean() < 0.5:
    df[age_col] = pd.to_numeric(df[age_col], errors="coerce")
    df[age_col] = df[age_col].fillna(df[age_col].median())
    base_numeric_features.append(age_col)

# ==========================================
# ⚙️ FEATURE ENGINEERING GEOQUÍMICO
# ==========================================
required_for_fe = ["Na2O", "K2O", "Fe2O3", "MgO", "CaO", "Al2O3", "SiO2"]
missing_fe = [c for c in required_for_fe if c not in df.columns]
if missing_fe:
    raise ValueError(f"Faltan columnas para feature engineering: {missing_fe}")

for c in required_for_fe:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["Alkali_Sum"]   = df["Na2O"] + df["K2O"]
df["Fe_Mg_Ratio"]  = df["Fe2O3"] / (df["MgO"] + 1e-6)
df["Ca_Al_Ratio"]  = df["CaO"] / (df["Al2O3"] + 1e-6)
df["Silica_Index"] = df["SiO2"] / (df["Al2O3"] + df["CaO"] + 1e-6)

engineered_features = [
    "Alkali_Sum",
    "Fe_Mg_Ratio",
    "Ca_Al_Ratio",
    "Silica_Index"
]

# ==========================================
# 🧪 TRAZAS NO-REE DEL CONTEXTO XGBOOST
# ==========================================
# OJO: Co, Ni y Cu aparecían como trazas en el XGBoost REE, pero en este proyecto
# forman parte de la definición de sum_ree. Por defensa académica se eliminan
# automáticamente de predictores cuando están en ree_target_components.
trace_features_xg_context = [
    "Zr_icpms", "Hf_icpms", "Th_icpms", "U_icpms",
    "Nb_icpms", "Ta_icpms", "Rb_icpms", "Cs_icpms",
    "Sr_icpms",
    "Co_icpms", "Ni_icpms", "Cu_icpms"
]

leakage_cols = set(ree_target_components + [TARGET, "sum_ree_ppm_original"])
trace_features = [
    c for c in trace_features_xg_context
    if c in df.columns and c not in leakage_cols
]

# Variables finales usadas por GPT
features = base_numeric_features + engineered_features + trace_features
features = [c for c in features if c in df.columns]
features = list(dict.fromkeys(features))  # elimina duplicados conservando orden

# Convertir predictores a numérico
for c in features:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ==========================================
# 🧪 CONTROL DE CALIDAD GEOQUÍMICA
# ==========================================
if "SUM (no water)" in df.columns:
    df["SUM (no water)"] = pd.to_numeric(df["SUM (no water)"], errors="coerce")
    df = df[
        (df["SUM (no water)"] >= 94) &
        (df["SUM (no water)"] <= 102)
    ].copy()

# Eliminar filas sin suficientes predictores.
# GPT puede tolerar algunos NaN en el prompt, pero el test debe tener información mínima.
df = df.dropna(subset=[TARGET]).copy()

# Identificadores para guardar resultados
id_cols = [
    "id_fila_original",
    "Sample",
    "Location",
    "Country"
]
id_cols = [c for c in id_cols if c in df.columns]

# ==========================================
# DATASET PARA GPT
# ==========================================
X = df[features].copy()
y = df[TARGET].copy()
y_ppm = df["sum_ree_ppm_original"].copy()
ids = df[id_cols].copy()

if len(X) <= TEST_SIZE:
    raise ValueError(
        f"Hay {len(X)} muestras disponibles, pero TEST_SIZE={TEST_SIZE}. "
        "Reduce TEST_SIZE."
    )

X_train, X_test, y_train, y_test, yppm_train, yppm_test, ids_train, ids_test = train_test_split(
    X,
    y,
    y_ppm,
    ids,
    test_size=TEST_SIZE,
    random_state=42
)

# Contexto estadístico del entrenamiento en escala log y ppm
ree_log_min = float(y_train.min())
ree_log_max = float(y_train.max())
ree_log_mean = float(y_train.mean())
ree_log_median = float(y_train.median())
ree_log_q25 = float(y_train.quantile(0.25))
ree_log_q75 = float(y_train.quantile(0.75))

ree_ppm_min = float(yppm_train.min())
ree_ppm_max = float(yppm_train.max())
ree_ppm_mean = float(yppm_train.mean())
ree_ppm_median = float(yppm_train.median())
ree_ppm_q25 = float(yppm_train.quantile(0.25))
ree_ppm_q75 = float(yppm_train.quantile(0.75))

X_test_gpt = X_test.head(N_TEST_GPT).copy()
y_test_gpt = y_test.head(N_TEST_GPT).copy()
yppm_test_gpt = yppm_test.head(N_TEST_GPT).copy()
ids_test_gpt = ids_test.head(N_TEST_GPT).copy()

print(f"\n🔧 Total muestras después de filtros: {len(X)}")
print(f"🔧 Entrenamiento de referencia: {len(X_train)} muestras")
print(f"🔧 Test externo: {len(X_test)} muestras")
print(f"🤖 Muestras para GPT: {len(X_test_gpt)}")
print(f"📌 Predictores usados ({len(features)}): {features}")
print(f"📌 Columnas excluidas por leakage: {[c for c in ree_target_components if c in df.columns]}")

# ==========================================
# PROMPT GPT
# ==========================================
def convertir_valor_json(valor):
    if pd.isna(valor):
        return None
    if isinstance(valor, (np.integer, int)):
        return int(valor)
    if isinstance(valor, (np.floating, float)):
        return float(valor)
    return str(valor)


def crear_prompt_muestra(row):
    datos = {
        col: convertir_valor_json(row[col])
        for col in features
    }

    prompt = f"""
Eres un modelo experto en geoquímica, tierras raras y regresión numérica.

Objetivo:
Estimar sum_ree para una muestra de roca usando exclusivamente las variables
proporcionadas. La predicción debe entregarse en escala log10(sum_ree).

Definición del target:
- sum_ree corresponde a la suma de los elementos medidos por ICP-MS definidos
  en el proyecto.
- Las columnas que forman directamente sum_ree fueron excluidas de los
  predictores para evitar data leakage.

Variables disponibles:
- Óxidos mayores: SiO2, TiO2, Al2O3, Fe2O3, MnO, MgO, CaO, Na2O, K2O y P2O5.
- Coordenadas: Longitude (X) y Latitude (Y), como contexto espacial.
- Features geoquímicos derivados:
  Alkali_Sum, Fe_Mg_Ratio, Ca_Al_Ratio y Silica_Index.
- Trazas no incluidas en la definición directa del target:
  Zr, Hf, Th, U, Nb, Ta, Rb, Cs y Sr, si están disponibles.

Contexto geoquímico:
- Los óxidos mayores describen composición, diferenciación, alcalinidad,
  afinidad máfica/félsica y posible alteración.
- Zr-Hf, Th-U y Nb-Ta pueden relacionarse con minerales accesorios,
  fraccionamiento magmático y enriquecimiento en elementos incompatibles.
- Rb-Cs reflejan afinidad alcalina, diferenciación y fluidos tardíos.
- Sr ayuda a interpretar plagioclasa, carbonatos y diferenciación.
- Las coordenadas pueden capturar continuidad espacial y dominios geológicos.

Distribución de sum_ree en entrenamiento:
Escala log10(sum_ree):
- Mínimo: {ree_log_min:.3f}
- Percentil 25: {ree_log_q25:.3f}
- Mediana: {ree_log_median:.3f}
- Promedio: {ree_log_mean:.3f}
- Percentil 75: {ree_log_q75:.3f}
- Máximo: {ree_log_max:.3f}

Escala original ppm:
- Mínimo: {ree_ppm_min:.3f}
- Percentil 25: {ree_ppm_q25:.3f}
- Mediana: {ree_ppm_median:.3f}
- Promedio: {ree_ppm_mean:.3f}
- Percentil 75: {ree_ppm_q75:.3f}
- Máximo: {ree_ppm_max:.3f}

Instrucciones:
- Analiza conjuntamente los óxidos mayores, razones geoquímicas, trazas y
  ubicación espacial.
- Usa la distribución del entrenamiento solo para calibrar la escala esperada.
- No respondas automáticamente con el promedio ni con la mediana.
- No inventes variables ni valores ausentes.
- Si hay datos faltantes, utiliza exclusivamente los datos disponibles.
- Devuelve una estimación numérica finita.
- La predicción debe estar en log10(sum_ree), no en ppm.
- No incluyas explicaciones ni texto fuera del JSON.

Responde exclusivamente con un JSON válido con esta estructura exacta:

{{
  "sum_ree_log_predicho": 0.0
}}

Datos de la muestra:
{json.dumps(datos, ensure_ascii=False, indent=2)}
"""
    return prompt

# ==========================================
# GPT PREDICTOR
# ==========================================
def predecir_ree_gpt(row, model=MODELO_GPT):
    prompt = crear_prompt_muestra(row)
    ultimo_error = None

    for intento in range(1, MAX_INTENTOS_GPT + 1):
        try:
            respuesta = client.responses.create(
                model=model,
                input=prompt,
                reasoning={"effort": REASONING_EFFORT_GPT},
                max_output_tokens=MAX_OUTPUT_TOKENS_GPT,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "prediccion_sum_ree",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "sum_ree_log_predicho": {"type": "number"}
                            },
                            "required": ["sum_ree_log_predicho"],
                            "additionalProperties": False
                        }
                    }
                }
            )

            texto = (respuesta.output_text or "").strip()
            if not texto:
                estado = getattr(respuesta, "status", "desconocido")
                detalle = getattr(respuesta, "incomplete_details", None)
                raise ValueError(
                    f"Respuesta sin texto (status={estado}, "
                    f"incomplete_details={detalle})"
                )

            data = json.loads(texto)
            pred_log = float(data["sum_ree_log_predicho"])

            if not np.isfinite(pred_log):
                raise ValueError(f"Predicción no finita: {pred_log}")

            return pred_log, texto

        except Exception as e:
            ultimo_error = f"{type(e).__name__}: {e}"
            print(
                f"\nError en predicción GPT "
                f"(intento {intento}/{MAX_INTENTOS_GPT}):"
            )
            print(ultimo_error)

            if intento < MAX_INTENTOS_GPT:
                time.sleep(2 ** (intento - 1))

    return np.nan, json.dumps(
        {"error": ultimo_error},
        ensure_ascii=False
    )

# ==========================================
# PREDICCIONES GPT
# ==========================================
predicciones_log = []
json_respuestas = []

for contador, (_, row) in enumerate(X_test_gpt.iterrows(), start=1):
    print(f"Prediciendo muestra {contador}/{len(X_test_gpt)}...")

    pred_log, json_txt = predecir_ree_gpt(row)
    predicciones_log.append(pred_log)
    json_respuestas.append(json_txt)

    time.sleep(0.3)

# ==========================================
# RESULTADOS
# ==========================================
df_resultados = ids_test_gpt.reset_index(drop=True).copy()
X_test_reset = X_test_gpt.reset_index(drop=True).copy()

df_resultados = pd.concat([df_resultados, X_test_reset], axis=1)

columnas_duplicadas = int(df_resultados.columns.duplicated().sum())
print("Columnas duplicadas detectadas tras concatenar: " f"{columnas_duplicadas}")
if columnas_duplicadas:
    print("Se conservará la primera aparición de cada columna duplicada.")

df_resultados = df_resultados.loc[:, ~df_resultados.columns.duplicated()].copy()

df_resultados["sum_ree_real_log"] = y_test_gpt.values
df_resultados["sum_ree_pred_GPT_log"] = predicciones_log
df_resultados["sum_ree_real_ppm"] = yppm_test_gpt.values
df_resultados["sum_ree_pred_GPT_ppm"] = 10 ** df_resultados["sum_ree_pred_GPT_log"]
df_resultados["Residual_log"] = df_resultados["sum_ree_real_log"] - df_resultados["sum_ree_pred_GPT_log"]
df_resultados["Error_abs_log"] = df_resultados["Residual_log"].abs()
df_resultados["Residual_ppm"] = df_resultados["sum_ree_real_ppm"] - df_resultados["sum_ree_pred_GPT_ppm"]
df_resultados["Error_abs_ppm"] = df_resultados["Residual_ppm"].abs()
df_resultados["JSON_GPT"] = json_respuestas

# Eliminar filas donde GPT falló
df_eval = df_resultados.dropna(subset=["sum_ree_real_log", "sum_ree_pred_GPT_log"]).copy()

predicciones_validas = int(df_resultados["sum_ree_pred_GPT_log"].notna().sum())
predicciones_fallidas = int(df_resultados["sum_ree_pred_GPT_log"].isna().sum())
print(f"Predicciones válidas: {predicciones_validas}")
print(f"Predicciones fallidas: {predicciones_fallidas}")

if len(df_eval) < 2:
    errores_gpt = [
        respuesta for respuesta in json_respuestas
        if respuesta and '"error"' in respuesta
    ]
    ejemplo_error = errores_gpt[0] if errores_gpt else "Sin detalle disponible"
    raise RuntimeError(
        "No hay suficientes predicciones GPT válidas para calcular métricas. "
        f"Primer error registrado: {ejemplo_error}"
    )

r2_log = r2_score(df_eval["sum_ree_real_log"], df_eval["sum_ree_pred_GPT_log"])
rmse_log = np.sqrt(mean_squared_error(df_eval["sum_ree_real_log"], df_eval["sum_ree_pred_GPT_log"]))
mae_log = mean_absolute_error(df_eval["sum_ree_real_log"], df_eval["sum_ree_pred_GPT_log"])

rmse_ppm = np.sqrt(mean_squared_error(df_eval["sum_ree_real_ppm"], df_eval["sum_ree_pred_GPT_ppm"]))
mae_ppm = mean_absolute_error(df_eval["sum_ree_real_ppm"], df_eval["sum_ree_pred_GPT_ppm"])

print("\n===================================")
print("RESULTADOS GPT COMO MODELO – REE")
print("===================================")
print(f"R² GPT log: {r2_log:.3f}")
print(f"RMSE GPT log: {rmse_log:.3f}")
print(f"MAE GPT log: {mae_log:.3f}")
print(f"RMSE GPT ppm: {rmse_ppm:.3f}")
print(f"MAE GPT ppm: {mae_ppm:.3f}")

print("\nPrimeras comparaciones:")
print(df_eval[[
    "sum_ree_real_log", "sum_ree_pred_GPT_log",
    "sum_ree_real_ppm", "sum_ree_pred_GPT_ppm",
    "Residual_log", "Error_abs_log"
]].head(20))

# ==========================================
# GUARDAR EXCEL Y JSON
# ==========================================
excel_path = f"{OUT_DIR}/resultados_GPT_REE_test{N_TEST_GPT}.xlsx"
json_path = f"{OUT_DIR}/resultados_GPT_REE_test{N_TEST_GPT}.json"

df_resultados.to_excel(excel_path, index=False)

duplicadas_antes_json = int(df_resultados.columns.duplicated().sum())
if duplicadas_antes_json:
    print(
        "Columnas duplicadas detectadas antes de guardar JSON: "
        f"{duplicadas_antes_json}. Se conservará la primera aparición."
    )
df_resultados = df_resultados.loc[:, ~df_resultados.columns.duplicated()].copy()

df_resultados.to_json(
    json_path,
    orient="records",
    indent=4,
    force_ascii=False
)

print(f"\n✅ Excel guardado en: {excel_path}")
print(f"✅ JSON guardado en: {json_path}")

# ==========================================
# GRÁFICO 1: REAL VS PREDICHO EN LOG
# ==========================================
plt.figure(figsize=(8, 8))
plt.scatter(
    df_eval["sum_ree_real_log"],
    df_eval["sum_ree_pred_GPT_log"],
    alpha=0.7,
    edgecolor="k"
)
mn = min(df_eval["sum_ree_real_log"].min(), df_eval["sum_ree_pred_GPT_log"].min())
mx = max(df_eval["sum_ree_real_log"].max(), df_eval["sum_ree_pred_GPT_log"].max())
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("sum_ree Real log10")
plt.ylabel("sum_ree Predicho GPT log10")
plt.title(f"GPT REE – Real vs Predicho log10\nR²={r2_log:.3f}, RMSE={rmse_log:.3f}")
plt.grid(alpha=0.3)
plt.savefig(f"{GRAF_DIR}/GPT_REE_real_vs_predicho_log.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
print(f"Gráfico guardado en: {GRAF_DIR}/GPT_REE_real_vs_predicho_log.png")

# ==========================================
# GRÁFICO 2: REAL VS PREDICHO EN PPM
# ==========================================
plt.figure(figsize=(8, 8))
plt.scatter(
    df_eval["sum_ree_real_ppm"],
    df_eval["sum_ree_pred_GPT_ppm"],
    alpha=0.7,
    edgecolor="k"
)
mn = min(df_eval["sum_ree_real_ppm"].min(), df_eval["sum_ree_pred_GPT_ppm"].min())
mx = max(df_eval["sum_ree_real_ppm"].max(), df_eval["sum_ree_pred_GPT_ppm"].max())
plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("sum_ree Real ppm")
plt.ylabel("sum_ree Predicho GPT ppm")
plt.title(f"GPT REE – Real vs Predicho ppm\nRMSE={rmse_ppm:.3f}")
plt.grid(alpha=0.3)
plt.savefig(f"{GRAF_DIR}/GPT_REE_real_vs_predicho_ppm.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
print(f"Gráfico guardado en: {GRAF_DIR}/GPT_REE_real_vs_predicho_ppm.png")

# ==========================================
# GRÁFICO 3: DISTRIBUCIÓN ESPACIAL
# ==========================================
if "Longitude (X)" in df_eval.columns and "Latitude (Y)" in df_eval.columns:
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        df_eval["Longitude (X)"],
        df_eval["Latitude (Y)"],
        c=df_eval["sum_ree_pred_GPT_log"],
        alpha=0.8,
        edgecolor="k"
    )
    plt.colorbar(scatter, label="sum_ree predicho GPT log10")
    plt.xlabel("Longitude (X)")
    plt.ylabel("Latitude (Y)")
    plt.title("Distribución espacial – Predicción GPT REE")
    plt.grid(alpha=0.3)
    plt.savefig(f"{GRAF_DIR}/GPT_REE_distribucion_espacial.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
    print(f"Gráfico guardado en: {GRAF_DIR}/GPT_REE_distribucion_espacial.png")
else:
    print("⚠️ No se encontraron coordenadas para gráfico espacial.")

# ==========================================
# GRÁFICO 4: MATRIZ DE CORRELACIÓN
# ==========================================
cols_corr = []
for col in features:
    if col in df_eval.columns:
        cols_corr.append(col)

cols_corr += [
    "sum_ree_real_log",
    "sum_ree_pred_GPT_log",
    "Residual_log",
    "Error_abs_log"
]

df_corr = df_eval[cols_corr].copy()
for col in df_corr.columns:
    df_corr[col] = pd.to_numeric(df_corr[col], errors="coerce")

df_corr = df_corr.dropna(axis=1, how="all")

plt.figure(figsize=(12, 10))
corr = df_corr.corr()
cax = plt.matshow(corr, fignum=1, cmap="coolwarm")
plt.colorbar(cax)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=8)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=8)
plt.title("Matriz de Correlación - Features y Predicción GPT REE", pad=20)
plt.tight_layout()
plt.savefig(f"{GRAF_DIR}/GPT_REE_correlacion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
print(f"Gráfico guardado en: {GRAF_DIR}/GPT_REE_correlacion_matrix.png")

# ==========================================
# GRÁFICO 5: RESIDUALES EN LOG
# ==========================================
plt.figure(figsize=(8, 6))
plt.hist(df_eval["Residual_log"], bins=12, edgecolor="k", alpha=0.75)
plt.axvline(0, linestyle="--")
plt.xlabel("Residual log: sum_ree real - sum_ree predicho GPT")
plt.ylabel("Frecuencia")
plt.title("Distribución de Residuales – GPT REE")
plt.grid(alpha=0.3)
plt.savefig(f"{GRAF_DIR}/GPT_REE_residuales_log.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
print(f"Gráfico guardado en: {GRAF_DIR}/GPT_REE_residuales_log.png")

# ==========================================
# GRÁFICO 6: ERROR ABSOLUTO POR MUESTRA
# ==========================================
plt.figure(figsize=(12, 6))
plt.bar(range(len(df_eval)), df_eval["Error_abs_log"])
plt.xlabel("Muestra de test")
plt.ylabel("Error absoluto log10")
plt.title("Error absoluto por muestra – GPT REE")
plt.grid(axis="y", alpha=0.3)
plt.savefig(f"{GRAF_DIR}/GPT_REE_error_absoluto_por_muestra.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
print(f"Gráfico guardado en: {GRAF_DIR}/GPT_REE_error_absoluto_por_muestra.png")

print("\n✅ Ejecución completa – GPT REE test externo")
