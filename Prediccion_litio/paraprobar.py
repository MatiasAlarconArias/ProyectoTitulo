from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# Carga de datos
df = pd.read_excel("base-de-datos.xlsx")

# EDA de la variable objetivo
VARIABLE_OBJETIVO = "Li_icpms"

if VARIABLE_OBJETIVO not in df.columns:
    raise KeyError(
        f"No se encontró la columna '{VARIABLE_OBJETIVO}' en el archivo Excel."
    )

# Los valores no numéricos, si existen, se consideran datos faltantes.
li = pd.to_numeric(df[VARIABLE_OBJETIVO], errors="coerce")

tabla_eda = pd.DataFrame(
    {
        "Estadística": [
            "Número inicial de registros",
            "Mediciones válidas de Li_icpms",
            "Datos faltantes de Li_icpms",
            "Media",
            "Mediana",
            "Desviación estándar",
            "Valor mínimo",
            "Percentil 25",
            "Percentil 75",
            "Valor máximo",
        ],
        "Valor": [
            len(df),
            li.notna().sum(),
            li.isna().sum(),
            li.mean(),
            li.median(),
            li.std(),
            li.min(),
            li.quantile(0.25),
            li.quantile(0.75),
            li.max(),
        ],
    }
)

print("\nTabla 3")
print("Estadísticas descriptivas de la variable objetivo Li_icpms\n")

tabla_presentacion = tabla_eda.astype({"Valor": "object"}).copy()
tabla_presentacion.loc[:2, "Valor"] = tabla_eda.loc[:2, "Valor"].map(
    lambda valor: f"{valor:,.0f}"
)
tabla_presentacion.loc[3:, "Valor"] = tabla_eda.loc[3:, "Valor"].map(
    lambda valor: f"{valor:,.3f}"
)
print(tabla_presentacion.to_string(index=False))

# Figura 2: distribución inicial de la concentración de litio
directorio_salida = Path("Prediccion_litio") / "graficos_temporales"
directorio_salida.mkdir(parents=True, exist_ok=True)
ruta_grafico = directorio_salida / "figura_2_distribucion_inicial_litio.png"

fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(
    li.dropna(),
    bins=30,
    color="#4C78A8",
    edgecolor="white",
    alpha=0.85,
)
ax.axvline(
    li.mean(),
    color="#E45756",
    linestyle="--",
    linewidth=2,
    label=f"Media: {li.mean():.2f} ppm",
)
ax.axvline(
    li.median(),
    color="#54A24B",
    linestyle="-.",
    linewidth=2,
    label=f"Mediana: {li.median():.2f} ppm",
)
ax.set_title("Distribución inicial de la concentración de litio")
ax.set_xlabel("Li_icpms (ppm)")
ax.set_ylabel("Frecuencia")
ax.legend()
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig(ruta_grafico, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\nFigura 2 guardada en: {ruta_grafico}")

# Figura 3: distribución espacial inicial de la concentración de litio
columnas_espaciales = ["Longitude (X)", "Latitude (Y)"]
columnas_faltantes = [col for col in columnas_espaciales if col not in df.columns]
if columnas_faltantes:
    raise KeyError(
        "No se encontraron las columnas espaciales: "
        + ", ".join(columnas_faltantes)
    )

datos_espaciales = pd.DataFrame(
    {
        "Longitud": pd.to_numeric(df["Longitude (X)"], errors="coerce"),
        "Latitud": pd.to_numeric(df["Latitude (Y)"], errors="coerce"),
        "Litio": li,
    }
).dropna()

ruta_espacial = directorio_salida / "figura_3_distribucion_espacial_litio.png"

fig, ax = plt.subplots(figsize=(9, 7))
puntos = ax.scatter(
    datos_espaciales["Longitud"],
    datos_espaciales["Latitud"],
    c=datos_espaciales["Litio"],
    cmap="viridis",
    s=30,
    alpha=0.8,
    edgecolors="none",
)
barra_color = fig.colorbar(puntos, ax=ax)
barra_color.set_label("Li_icpms (ppm)")
ax.set_title("Distribución espacial inicial de la concentración de litio")
ax.set_xlabel("Longitud")
ax.set_ylabel("Latitud")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(ruta_espacial, dpi=300, bbox_inches="tight")
plt.close(fig)

print(
    f"Figura 3 guardada en: {ruta_espacial} "
    f"({len(datos_espaciales)} muestras con coordenadas válidas)"
)
