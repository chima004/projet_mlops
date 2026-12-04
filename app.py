
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Chemin du modèle
MODEL_PATH = Path(__file__).parent / "models" / "iris_model.joblib"

# Création de l'application
app = FastAPI(
    title="Iris Prediction API",
    description="API REST pour prédire les espèces de fleurs Iris",
    version="1.0.0"
)

# Chargement du modèle
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Erreur de chargement du modèle : {e}")


# Structure des données reçues
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Route de prédiction
@app.post("/predict")
def predict(data: IrisInput):
    try:
        sample = np.array([[
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width
        ]])

        # Retourner la classe numérique : 0, 1 ou 2
        prediction = int(model.predict(sample)[0])

        return {"prediction": prediction}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la prédiction : {str(e)}"
        )

