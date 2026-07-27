# %%
# ==========================================
# PROYECTO IA - MARVEL BOX OFFICE
# Carga de librerías
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Configuración de gráficos
plt.style.use('ggplot')

# %%
# Leer el dataset

df = pd.read_csv("marvel_box_office.csv")

# Mostrar las primeras filas
df.head()

# %%
# Información general del dataset

df.info()

# %%
# Ver todas las columnas

print(df.columns.tolist())

# %%
# Verificar registros duplicados
print("Películas duplicadas:", df.duplicated().sum())
print("Filas y columnas:", df.shape)

# %%
df.describe()

# %%
# Convertir a millones
recaudacion_millones = df["Worldwide Box Office"] / 1000000

plt.hist(recaudacion_millones,
         bins=15,
         color="red",
         edgecolor="black")

plt.title("Distribución de la recaudación mundial de las películas de Marvel", fontsize=14)
plt.xlabel("Recaudación mundial (Millones de dólares)", fontsize=12)
plt.ylabel("Cantidad de películas", fontsize=12)

# Mostrar marcas cada 250 millones
plt.xticks(np.arange(0, 3001, 250), rotation=45)

plt.grid(True, linestyle="--", alpha=0.5)

plt.show()

# %%
# Top 10 películas con mayor recaudación

top10 = df.sort_values(
    by="Worldwide Box Office",
    ascending=False
).head(10)

plt.figure(figsize=(12,6))

plt.barh(
    top10["Movie"],
    top10["Worldwide Box Office"]/1000000,
    color="royalblue"
)

plt.xlabel("Recaudación Mundial (Millones USD)")
plt.ylabel("Película")
plt.title("Top 10 películas de Marvel con mayor recaudación")

plt.gca().invert_yaxis()

plt.grid(axis="x", alpha=0.3)

plt.show()

# %%
recaudacion_anual = df.groupby("Release Year")["Worldwide Box Office"].sum()/1000000

plt.figure(figsize=(14,6))

plt.plot(
    recaudacion_anual.index,
    recaudacion_anual.values,
    marker="o",
    linewidth=2
)

plt.title("Recaudación total por año")

plt.xlabel("Año")

plt.ylabel("Millones USD")

plt.grid(alpha=0.3)

plt.show()

# %%
top_directores = df.groupby("Director")["Worldwide Box Office"].sum().sort_values(ascending=False).head(10)

plt.figure(figsize=(12,6))

plt.barh(
    top_directores.index,
    top_directores.values/1000000
)

plt.title("Top 10 directores por recaudación")

plt.xlabel("Millones USD")

plt.gca().invert_yaxis()

plt.show()

# %%
plt.figure(figsize=(12,10))

columnas = [
    "Budget",
    "Worldwide Box Office",
    "IMDb Score",
    "Meta Score",
    "Tomatometer",
    "Rotten Tomato Audience Score",
    "Run Time In Minutes"
]

correlacion = df[columnas].corr()

sns.heatmap(
    correlacion,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Matriz de correlación")

plt.show()

# %%
# Verificar valores nulos
print(df.isnull().sum())

# %%
# Variables de entrada (X)

X = df[[
    "Budget",
    "IMDb Score",
    "Meta Score",
    "Tomatometer",
    "Rotten Tomato Audience Score",
    "Run Time In Minutes",
    "Release Year"
]]

# Variable objetivo (Y)

y = df["Worldwide Box Office"]

print(X.head())
print(y.head())

# %%
import tensorflow as tf

print(tf.__version__)

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# %%
from sklearn.preprocessing import StandardScaler

# Escalar la variable objetivo (Y)
scaler_y = StandardScaler()

y_train = scaler_y.fit_transform(y_train.values.reshape(-1,1))
y_test = scaler_y.transform(y_test.values.reshape(-1,1))

# %%
modelo = Sequential()

modelo.add(Dense(64, activation='relu', input_shape=(X_train.shape[1],)))

modelo.add(Dense(32, activation='relu'))

modelo.add(Dense(16, activation='relu'))

modelo.add(Dense(1))

# %%
modelo.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

modelo.summary()

# %%
historial = modelo.fit(
    X_train,
    y_train,
    validation_split=0.20,
    epochs=100,
    batch_size=8,
    verbose=1
)

# %%
loss, mae = modelo.evaluate(X_test, y_test)

print("Error (Loss):", loss)
print("Error absoluto medio (MAE):", mae)

# %%
predicciones = modelo.predict(X_test)

predicciones[:10]

# %%
# Predicciones del modelo
predicciones = modelo.predict(X_test)

# Convertir a valores originales
predicciones_original = scaler_y.inverse_transform(predicciones)
y_test_original = scaler_y.inverse_transform(y_test)

# Mostrar las primeras 10 predicciones
for i in range(10):
    print(f"Real: ${y_test_original[i][0]:,.0f} | Predicción: ${predicciones_original[i][0]:,.0f}")

# %%
resultados = pd.DataFrame({
    "Valor Real": y_test_original.flatten(),
    "Valor Predicho": predicciones_original.flatten()
})

resultados.head(10)

# %%
plt.figure(figsize=(12,6))

plt.plot(
    resultados["Valor Real"].values,
    label="Valor Real",
    marker="o"
)

plt.plot(
    resultados["Valor Predicho"].values,
    label="Predicción",
    marker="x"
)

plt.title("Comparación entre valores reales y predichos")

plt.xlabel("Películas")

plt.ylabel("Recaudación (USD)")

plt.legend()

plt.grid()

plt.show()

# %%
plt.figure(figsize=(10,6))

plt.plot(historial.history['loss'], label='Entrenamiento')
plt.plot(historial.history['val_loss'], label='Validación')

plt.title('Evolución de la pérdida del modelo')
plt.xlabel('Épocas')
plt.ylabel('Loss (Error)')
plt.legend()

plt.grid(True)

plt.show()

# %%
from sklearn.metrics import r2_score

r2 = r2_score(y_test_original, predicciones_original)

print("R²:", r2)

# %%
from sklearn.metrics import mean_absolute_error

mae = mean_absolute_error(y_test_original, predicciones_original)

print(f"MAE: ${mae:,.0f}")

# %%
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(y_test_original, predicciones_original)

print(f"MSE: {mse:,.0f}")

# %%
resultados.to_csv("Predicciones_Marvel.csv", index=False)

print("Archivo guardado correctamente.")

