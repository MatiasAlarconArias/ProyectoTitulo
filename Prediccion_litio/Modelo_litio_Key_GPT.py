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
TARGET = "Li_icpms"

# Se puede cambiar temporalmente a 5 o 10 para pruebas baratas.
N_TEST_GPT = 50

# Modelo GPT-5 para pruebas
MODELO_GPT = "gpt-5"
MAX_INTENTOS_GPT = 3
MAX_OUTPUT_TOKENS_GPT = 2000
REASONING_EFFORT_GPT = "low"

# Carpetas de salida
OUT_DIR = "Prediccion_litio"
GRAF_DIR = "Prediccion_litio/graficos"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(GRAF_DIR, exist_ok=True)

# ==========================================
# CARGA DE DATOS
# ==========================================
df = pd.read_excel(ARCHIVO_EXCEL)

# Guardamos índice original para identificar la muestra
df["id_fila_original"] = df.index

# ==========================================
# LIMPIEZA DE LÍMITES DE DETECCIÓN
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
# VARIABLES
# ==========================================
base_numeric_features = [
    "SiO2", "TiO2", "Al2O3", "Fe2O3", "MnO",
    "MgO", "CaO", "Na2O", "K2O", "P2O5",
    "Longitude (X)", "Latitude (Y)"
]

trace_features = [
    "Th_icpms", "U_icpms",
    "Rb_icpms", "Cs_icpms",
    "Nb_icpms", "Ta_icpms",
    "Pb_icpms", "Ba_icpms",
    "Sr_icpms", "Zr_icpms",
    "V_icpms", "Hf_icpms"
]

trace_features = [c for c in trace_features if c in df.columns]

categorical_cols = [
    "Geologycal_age",
    "Sample_type",
    "Rock_type",
    "Arc",
    "Domain"
]

# Identificadores para guardar en el Excel
id_cols = [
    "id_fila_original",
    "Sample",
    "Location",
    "Country"
]

id_cols = [c for c in id_cols if c in df.columns]

features = base_numeric_features + trace_features + categorical_cols
features = [c for c in features if c in df.columns]

# ==========================================
# NORMALIZACIÓN DE CATEGÓRICAS
# ==========================================
for col in categorical_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df[col] = df[col].fillna("unknown")

# ==========================================
# FILTROS IGUALES AL RF
# ==========================================
df = df[df[TARGET].notnull()].copy()

p_low, p_high = df[TARGET].quantile([0.025, 0.975])

df_clean = df[
    (df[TARGET] >= p_low) &
    (df[TARGET] <= p_high)
].copy()

if "SUM (no water)" in df_clean.columns:
    df_clean = df_clean[
        (df_clean["SUM (no water)"] >= 94) &
        (df_clean["SUM (no water)"] <= 102)
    ]

df_labeled = df_clean.reset_index(drop=True)

# ==========================================
# DATASET PARA GPT
# ==========================================
X = df_labeled[features].copy()
y = df_labeled[TARGET].copy()

ids = df_labeled[id_cols].copy()

# Mismo test externo de 50 muestras
X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
    X,
    y,
    ids,
    test_size=50,
    random_state=42
)

# Contexto estadístico del conjunto de entrenamiento para orientar a GPT
li_min = float(y_train.min())
li_max = float(y_train.max())
li_mean = float(y_train.mean())
li_median = float(y_train.median())
li_q25 = float(y_train.quantile(0.25))
li_q75 = float(y_train.quantile(0.75))

X_test_gpt = X_test.head(N_TEST_GPT).copy()
y_test_gpt = y_test.head(N_TEST_GPT).copy()
ids_test_gpt = ids_test.head(N_TEST_GPT).copy()

print(f"Muestras para GPT: {len(X_test_gpt)}")

# ==========================================
# PROMPT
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
Eres un modelo experto en geoquímica y regresión numérica.

Objetivo:
Estimar Li_icpms para una muestra de roca usando exclusivamente las variables
proporcionadas.

Contexto geoquímico:
- Li_icpms corresponde a la concentración de litio medida por ICP-MS.
- SiO2, TiO2, Al2O3, Fe2O3, MnO, MgO, CaO, Na2O, K2O y P2O5 representan
  la composición química principal de la roca.
- Th, U, Rb, Cs, Nb, Ta, Pb, Ba, Sr, Zr, V y Hf aportan información sobre
  diferenciación magmática, alteración, enriquecimiento geoquímico y afinidad
  de la muestra.
- Longitude (X) y Latitude (Y) representan la ubicación espacial.
- Geologycal_age, Sample_type, Rock_type, Arc y Domain describen el contexto
  geológico, petrográfico y tectónico.
- El litio puede estar relacionado con diferenciación magmática, alteración
  y enriquecimiento en elementos incompatibles.

Distribución de Li_icpms en el conjunto de entrenamiento:
- Mínimo: {li_min:.3f}
- Percentil 25: {li_q25:.3f}
- Mediana: {li_median:.3f}
- Promedio: {li_mean:.3f}
- Percentil 75: {li_q75:.3f}
- Máximo: {li_max:.3f}

Instrucciones:
- Analiza conjuntamente los óxidos mayores, elementos traza, ubicación y
  categorías geológicas.
- Considera las relaciones geoquímicas entre las variables, evitando basarte
  en una sola variable de forma aislada.
- Ajusta la predicción a las características específicas de la muestra.
- Utiliza la distribución del entrenamiento únicamente para calibrar la escala
  de la predicción.
- No respondas automáticamente con el promedio o la mediana.
- No inventes variables ni valores ausentes.
- Si existen datos faltantes, utiliza exclusivamente los datos disponibles.
- Devuelve una estimación numérica finita y no negativa.
- No incluyas explicaciones ni texto fuera del JSON.

Responde exclusivamente con un JSON válido que tenga esta estructura exacta:

{{
  "Li_icpms_predicho": 0.0
}}

Datos de la muestra:
{json.dumps(datos, ensure_ascii=False, indent=2)}
"""
    return prompt

# ==========================================
# GPT PREDICTOR
# ==========================================
def predecir_li_gpt(row, model=MODELO_GPT):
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
                        "name": "prediccion_litio",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "Li_icpms_predicho": {"type": "number"}
                            },
                            "required": ["Li_icpms_predicho"],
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
            prediccion = float(data["Li_icpms_predicho"])

            if not np.isfinite(prediccion) or prediccion < 0:
                raise ValueError(f"Predicción inválida: {prediccion}")

            return prediccion, texto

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
predicciones = []
json_respuestas = []

for contador, (_, row) in enumerate(X_test_gpt.iterrows(), start=1):
    print(f"Prediciendo muestra {contador}/{len(X_test_gpt)}...")

    pred, json_txt = predecir_li_gpt(row)
    predicciones.append(pred)
    json_respuestas.append(json_txt)

    time.sleep(0.3)

# ==========================================
# RESULTADOS
# ==========================================
df_resultados = ids_test_gpt.reset_index(drop=True).copy()

# Agregamos también las variables usadas por GPT
X_test_reset = X_test_gpt.reset_index(drop=True).copy()

df_resultados = pd.concat(
    [df_resultados, X_test_reset],
    axis=1
)

columnas_duplicadas = int(df_resultados.columns.duplicated().sum())
print(
    "Columnas duplicadas detectadas tras concatenar: "
    f"{columnas_duplicadas}"
)
if columnas_duplicadas:
    print("Se conservará la primera aparición de cada columna duplicada.")

df_resultados = df_resultados.loc[
    :, ~df_resultados.columns.duplicated()
].copy()

df_resultados["Li_real"] = y_test_gpt.values
df_resultados["Li_pred_GPT"] = predicciones
df_resultados["Residual"] = df_resultados["Li_real"] - df_resultados["Li_pred_GPT"]
df_resultados["Error_abs"] = df_resultados["Residual"].abs()
df_resultados["JSON_GPT"] = json_respuestas

# Eliminar filas donde GPT falló
df_eval = df_resultados.dropna(subset=["Li_real", "Li_pred_GPT"]).copy()

predicciones_validas = int(df_resultados["Li_pred_GPT"].notna().sum())
predicciones_fallidas = int(df_resultados["Li_pred_GPT"].isna().sum())
print(f"Predicciones válidas: {predicciones_validas}")
print(f"Predicciones fallidas: {predicciones_fallidas}")

if df_eval.empty:
    excel_fallos = f"{OUT_DIR}/resultados_GPT_litio_test{N_TEST_GPT}_fallidos.xlsx"
    json_fallos = f"{OUT_DIR}/resultados_GPT_litio_test{N_TEST_GPT}_fallidos.json"
    df_resultados.to_excel(excel_fallos, index=False)
    df_resultados.to_json(
        json_fallos,
        orient="records",
        indent=4,
        force_ascii=False
    )
    raise SystemExit(
        "No hubo predicciones válidas. Se guardaron los errores de la API en "
        f"{json_fallos}"
    )

r2 = (
    r2_score(df_eval["Li_real"], df_eval["Li_pred_GPT"])
    if len(df_eval) >= 2
    else np.nan
)
rmse = np.sqrt(mean_squared_error(df_eval["Li_real"], df_eval["Li_pred_GPT"]))
mae = mean_absolute_error(df_eval["Li_real"], df_eval["Li_pred_GPT"])

print("\n===================================")
print("RESULTADOS GPT COMO MODELO")
print("===================================")
print(f"R² GPT: {r2:.3f}")
print(f"RMSE GPT: {rmse:.3f}")
print(f"MAE GPT: {mae:.3f}")

print("\nPrimeras comparaciones:")
print(df_eval[["Li_real", "Li_pred_GPT", "Residual", "Error_abs"]].head(20))

# ==========================================
# GUARDAR EXCEL Y JSON
# ==========================================
excel_path = f"{OUT_DIR}/resultados_GPT_litio_test50.xlsx"
json_path = f"{OUT_DIR}/resultados_GPT_litio_test50.json"

df_resultados.to_excel(excel_path, index=False)

# Defensa adicional requerida por orient="records".
duplicadas_antes_json = int(df_resultados.columns.duplicated().sum())
if duplicadas_antes_json:
    print(
        "Columnas duplicadas detectadas antes de guardar JSON: "
        f"{duplicadas_antes_json}. Se conservará la primera aparición."
    )
df_resultados = df_resultados.loc[
    :, ~df_resultados.columns.duplicated()
].copy()

df_resultados.to_json(
    json_path,
    orient="records",
    indent=4,
    force_ascii=False
)

print(f"\n✅ Excel guardado en: {excel_path}")
print(f"✅ JSON guardado en: {json_path}")

# ==========================================
# GRÁFICO 1: REAL VS PREDICHO
# Similar al RF
# ==========================================
plt.figure(figsize=(8, 8))

plt.scatter(
    df_eval["Li_real"],
    df_eval["Li_pred_GPT"],
    alpha=0.7,
    edgecolor="k"
)

mn = min(df_eval["Li_real"].min(), df_eval["Li_pred_GPT"].min())
mx = max(df_eval["Li_real"].max(), df_eval["Li_pred_GPT"].max())

plt.plot([mn, mx], [mn, mx], "r--")
plt.xlabel("Li Real")
plt.ylabel("Li Predicho GPT")
plt.title(f"GPT – Real vs Predicho\nR²={r2:.3f}, RMSE={rmse:.3f}")
plt.grid(alpha=0.3)

plt.savefig(
    f"{GRAF_DIR}/GPT_real_vs_predicho.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"Gráfico guardado en: {GRAF_DIR}/GPT_real_vs_predicho.png")

# ==========================================
# GRÁFICO 2: DISTRIBUCIÓN ESPACIAL
# Similar al RF
# ==========================================
if "Longitude (X)" in df_eval.columns and "Latitude (Y)" in df_eval.columns:
    plt.figure(figsize=(8, 6))

    scatter = plt.scatter(
        df_eval["Longitude (X)"],
        df_eval["Latitude (Y)"],
        c=df_eval["Li_pred_GPT"],
        alpha=0.8,
        edgecolor="k"
    )

    plt.colorbar(scatter, label="Li predicho GPT")
    plt.xlabel("Longitude (X)")
    plt.ylabel("Latitude (Y)")
    plt.title("Distribución espacial – Predicción GPT")
    plt.grid(alpha=0.3)

    plt.savefig(
        f"{GRAF_DIR}/GPT_distribucion_espacial.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print(f"Gráfico guardado en: {GRAF_DIR}/GPT_distribucion_espacial.png")
else:
    print("⚠️ No se encontraron coordenadas para gráfico espacial.")

# ==========================================
# GRÁFICO 3: MATRIZ DE CORRELACIÓN
# Similar al RF, usando variables numéricas + Li_real + Li_pred
# ==========================================
cols_corr = []

for col in base_numeric_features + trace_features:
    if col in df_eval.columns:
        cols_corr.append(col)

cols_corr += ["Li_real", "Li_pred_GPT", "Residual", "Error_abs"]

df_corr = df_eval[cols_corr].copy()

for col in df_corr.columns:
    df_corr[col] = pd.to_numeric(df_corr[col], errors="coerce")

df_corr = df_corr.dropna(axis=1, how="all")

plt.figure(figsize=(12, 10))
corr = df_corr.corr()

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

plt.title("Matriz de Correlación - Features y Predicción GPT", pad=20)
plt.tight_layout()

plt.savefig(
    f"{GRAF_DIR}/GPT_correlacion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"Gráfico guardado en: {GRAF_DIR}/GPT_correlacion_matrix.png")

# ==========================================
# GRÁFICO 4: RESIDUALES
# Extra útil para GPT
# ==========================================
plt.figure(figsize=(8, 6))

plt.hist(
    df_eval["Residual"],
    bins=12,
    edgecolor="k",
    alpha=0.75
)

plt.axvline(0, linestyle="--")
plt.xlabel("Residual: Li real - Li predicho GPT")
plt.ylabel("Frecuencia")
plt.title("Distribución de Residuales – GPT")
plt.grid(alpha=0.3)

plt.savefig(
    f"{GRAF_DIR}/GPT_residuales.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(f"Gráfico guardado en: {GRAF_DIR}/GPT_residuales.png")

# ==========================================
# GRÁFICO 5: ERROR ABSOLUTO POR MUESTRA
# Para ver qué muestras se equivocó más
# ==========================================
plt.figure(figsize=(12, 6))

plt.bar(
    range(len(df_eval)),
    df_eval["Error_abs"]
)

plt.xlabel("Muestra de test")
plt.ylabel("Error absoluto")
plt.title("Error absoluto por muestra – GPT")
plt.grid(axis="y", alpha=0.3)

plt.savefig(
    f"{GRAF_DIR}/GPT_error_absoluto_por_muestra.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close()

print(
    "Gráfico guardado en: "
    f"{GRAF_DIR}/GPT_error_absoluto_por_muestra.png"
)

print("\n✅ Ejecución completa – GPT Litio test externo")
