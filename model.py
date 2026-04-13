import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# cargar datos
df = pd.read_csv("data/creditcard.csv")

# variables
X = df.drop("Class", axis=1)
y = df["Class"]

# dividir datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# aplicar SMOTE
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("Después de SMOTE:")
print(y_train_res.value_counts())

#  modelo Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_res, y_train_res)

# predicción
y_pred = model.predict(X_test)

# evaluación
print(classification_report(y_test, y_pred))