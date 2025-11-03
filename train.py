from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
import json
import joblib

# Charger le jeu de données
iris = load_iris()
X = iris.data
y = iris.target

# Séparer en entraînement/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Entraîner le modèle
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# Evaluation
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Sauvegarder le modele
joblib.dump(clf, 'models/iris_model.pkl')

# Sauvegarder les metriques
metrics = {
    "accuracy": accuracy,
    "n_estimators": 100,
    "test_size": len(X_test)
}

with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"Accuracy: {accuracy:.4f}")
