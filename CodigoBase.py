import pandas as pd

# Leer el archivo Excel y cargarlo en un DataFrame
df = pd.read_excel('base-de-datos.xlsx')

# Mostrar las primeras 5 filas del DataFrame
print("\n▶ Primeras filas del archivo:")
print(df.head())
