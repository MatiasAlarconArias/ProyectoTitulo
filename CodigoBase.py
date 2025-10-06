import pandas as pd

# Cargar el archivo Excel, omitiendo la primera fila si es solo un título
df = pd.read_excel('base-de-datos.xlsx', skiprows=1)

# Mostrar las primeras 5 filas del DataFrame
print("\n▶ Primeras filas del archivo:")
print(df.head())
