import os
import sys
import subprocess
import numpy as np
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

MODEL_PATH = "models/iris_model.joblib"


# 1. Installation des dépendances
def install_dependencies():
    print("Installation des dependances...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], check=True
    )


# 2. Préparation des données
def prepare_data():
    print("Preparation des donnees...")

    iris = load_iris()
    X = iris.data
    y = iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    return X_train, X_test, y_train, y_test


# 3. Entraînement du modèle
def train_model(X_train, y_train):
    print("Entrainement du modele...")

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    model.fit(X_train, y_train)

    return model


# 4. Sauvegarde du modèle
def save_model(model):
    print("Sauvegarde du modele...")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Modele sauvegarde dans {MODEL_PATH}")


# 5. Chargement du modèle
def load_model():
    print("Chargement du modele...")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Le modele sauvegarde est introuvable.")

    return joblib.load(MODEL_PATH)


# 6. Évaluation du modèle
def evaluate_model(model, X_test, y_test):
    print("Evaluation du modele...")

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy : {accuracy:.2%}")
    print("\nRapport de classification :")
    print(classification_report(y_test, predictions))

    return accuracy


# 7. Prédiction
def predict(sample):
    model = load_model()

    prediction = model.predict(np.array(sample).reshape(1, -1))[0]
    iris = load_iris()

    result = iris.target_names[prediction]

    print(f"Prediction : {result}")
    return result


# Exécution complète du projet
def main():
    X_train, X_test, y_train, y_test = prepare_data()

    model = train_model(X_train, y_train)

    save_model(model)

    loaded_model = load_model()

    evaluate_model(loaded_model, X_test, y_test)

    predict([5.1, 3.5, 1.4, 0.2])


if __name__ == "__main__":
    main()
