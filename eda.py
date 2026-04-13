import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

print("Archivos en data:", os.listdir("data"))

# cargar dataset
df = pd.read_csv("data/creditcard.csv")

# ver estructura
print("\nINFO:")
print(df.info())

print("\nPRIMERAS FILAS:")
print(df.head())


# DISTRIBUCIÓN DE CLASES

print("\nDISTRIBUCIÓN:")
print(df['Class'].value_counts())

sns.countplot(x='Class', data=df)
plt.title("Distribución de Fraude (1) vs Normal (0)")
plt.show()


# DISTRIBUCIÓN DE MONTOS

plt.figure(figsize=(10,5))
sns.histplot(df['Amount'], bins=50)
plt.title("Distribución de Montos")
plt.show()

#  DISTRIBUCIÓN DE TIEMPO

plt.figure(figsize=(10,5))
sns.histplot(df['Time'], bins=50)
plt.title("Distribución del Tiempo")
plt.show()