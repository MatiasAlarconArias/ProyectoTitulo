# =====================
# 📊 EDA SIN GRÁFICOS 
# =====================

import pandas as pd
import numpy as np

# ============================================
# 📥 Cargar el archivo Excel
# ============================================
df = pd.read_excel("base-de-datos.xlsx")

print("============================================")
print("🔍 EXPLORACIÓN INICIAL DEL DATASET")
print("============================================")
print("Dimensiones (filas, columnas):", df.shape)
print("\nColumnas disponibles:")
print(df.columns.tolist())

print("\nTipos de datos por columna:")
print(df.dtypes)

print("\nPrimeras 5 filas:")
print(df.head())

# ============================================
# 🧹 Limpieza y revisión básica
# ============================================
print("\n============================================")
print("🧹 CALIDAD DE LOS DATOS")
print("============================================")

print("\nValores nulos por columna:")
print(df.isnull().sum())

print("\nPorcentaje de valores nulos (%):")
print((df.isnull().mean() * 100).round(2))

print("\nCantidad de duplicados:", df.duplicated().sum())
df.drop_duplicates(inplace=True)

# ============================================
# 🔢 Valores únicos y cardinalidad
# ============================================
print("\n============================================")
print("🔢 VALORES ÚNICOS POR COLUMNA")
print("============================================")

for col in df.columns:
    print(f"{col}: {df[col].nunique()} valores únicos")

# ============================================
# 📈 Estadísticas descriptivas
# ============================================
print("\n============================================")
print("📈 ESTADÍSTICAS DESCRIPTIVAS")
print("============================================")

print("\nVariables numéricas:")
print(df.describe().T)

print("\nVariables categóricas:")
print(df.describe(include='object').T)

# ============================================
# 📏 Rango de valores (para detectar outliers)
# ============================================
print("\n============================================")
print("📏 RANGOS DE VALORES NUMÉRICOS")
print("============================================")

for col in df.select_dtypes(include=np.number).columns:
    minimo = df[col].min()
    maximo = df[col].max()
    print(f"{col}: min={minimo}, max={maximo}")

# ============================================
# 🧠 Conclusión preliminar
# ============================================
print("\n============================================")
print("🧠 CONCLUSIÓN PRELIMINAR")
print("============================================")

print(f"- El dataset contiene {df.shape[0]} filas y {df.shape[1]} columnas.")
print(f"- Se detectaron {df.duplicated().sum()} filas duplicadas (eliminadas si existían).")

# Identificar columnas con muchos nulos
nulos_altos = df.columns[df.isnull().mean() > 0.3].tolist()
if len(nulos_altos) > 0:
    print(f"- Columnas con más del 30% de nulos: {nulos_altos}")
else:
    print("- No hay columnas con más del 30% de valores nulos.")

print("\n✅ EDA textual completo. Revisa los resultados para planificar limpieza o modelado.")

# ============================================
# 🧠 CONCLUSIÓN PRELIMINAR + DISTRIBUCIÓN DE ETIQUETAS
# ============================================

print("\n============================================")
print("🧠 CONCLUSIÓN PRELIMINAR")
print("============================================")

print(f"- El dataset contiene {df.shape[0]} filas y {df.shape[1]} columnas.")
print(f"- Se detectaron {df.duplicated().sum()} filas duplicadas (eliminadas si existían).")

# Identificar columnas con muchos nulos
nulos_altos = df.columns[df.isnull().mean() > 0.3].tolist()
if len(nulos_altos) > 0:
    print(f"- Columnas con más del 30% de nulos: {nulos_altos}")
else:
    print("- No hay columnas con más del 30% de valores nulos.")

# ============================================
# 🧾 DISTRIBUCIÓN DE ETIQUETAS (Li_icpms)
# ============================================

target = "Li_icpms"

if target in df.columns:
    etiquetadas = df[df[target].notnull()]
    no_etiquetadas = df[df[target].isnull()]

    print("\n============================================")
    print("🔎 DISTRIBUCIÓN DE MUESTRAS (ETIQUETADAS / SIN ETIQUETA)")
    print("============================================")
    print(f"🔹 Muestras con etiqueta (Li_icpms disponible): {len(etiquetadas)}")
    print(f"🔹 Muestras sin etiqueta (Li_icpms faltante): {len(no_etiquetadas)}")
    print(f"📊 Proporción de datos conocidos: {len(etiquetadas) / df.shape[0] * 100:.2f}%")
else:
    print("\n⚠️ No se encontró la columna 'Li_icpms' en el dataset.")

print("\n✅ EDA textual completo. Revisa los resultados para planificar limpieza o modelado.")
