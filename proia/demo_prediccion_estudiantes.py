import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


try:
    df = pd.read_csv("student-mat-aprobo.csv", sep=";")
except FileNotFoundError:
    print("Error: Asegúrate de que el archivo 'student-mat-aprobo.csv' esté en el mismo directorio.")
    exit()


df.columns = df.columns.str.strip()
le = LabelEncoder()
y = le.fit_transform(df["Aprobo"])


X = df.drop(["Aprobo", "G3"], axis=1) 


X = pd.get_dummies(X, drop_first=True) 

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)


modelos = {
    "Regresión Logística (Class Weight, sin G3)": LogisticRegression(
        solver='liblinear', 
        random_state=42, 
        class_weight='balanced'
    ),
    "Árbol de Decisión (sin G3)": DecisionTreeClassifier(random_state=42), 
    "Random Forest (Class Weight, sin G3)": RandomForestClassifier(
        random_state=42,
        class_weight='balanced'
    )
}


resultados = {}
best_rf_model = None
target_names = le.classes_

for nombre, modelo in modelos.items():
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    reporte = classification_report(y_test, y_pred, target_names=target_names)
    matriz = confusion_matrix(y_test, y_pred)
    scores = cross_val_score(modelo, X_scaled, y, cv=5)
    cv_mean = scores.mean()
    
    resultados[nombre] = {
        "Accuracy": accuracy, 
        "Reporte": reporte, 
        "Matriz": matriz, 
        "CV_Accuracy": cv_mean
    }
    
    if "Random Forest" in nombre:
        best_rf_model = modelo
    

    print(f"\n=== {nombre} ===")
    print("Accuracy (Test):", accuracy)
    print("Reporte de clasificación:\n", reporte)
    print("Matriz de confusión:\n", matriz)
    print("Validación cruzada (5 folds) Accuracy promedio:", cv_mean)


print("\n" + "="*40)
print("🏆 RESUMEN DE RENDIMIENTO (SIN G3) 🏆")
print("="*40)
mejor_modelo = max(resultados.items(), key=lambda x: x[1]['CV_Accuracy'])
print(f"El mejor modelo (por Validación Cruzada) es: {mejor_modelo[0]} con un Accuracy de {mejor_modelo[1]['CV_Accuracy']:.4f}")


if best_rf_model:
    feature_importances = pd.Series(best_rf_model.feature_importances_, index=X.columns)
    
    print("\n" + "="*40)
    print("🔍 TOP 10 FACTORES MÁS INFLUYENTES (Random Forest SIN G3) 🔍")
    print("="*40)
    print(feature_importances.nlargest(10).sort_values(ascending=False))