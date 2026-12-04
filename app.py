from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main import MODEL_PATH
from model_pipeline import load_model, predict_customer

app = FastAPI(title="API Churn Modelling")

# Chargement du modèle depuis le disque au démarrage
try:
    model = load_model(MODEL_PATH)
    print("Model loaded from", MODEL_PATH)
except Exception as e:
    model = None
    print(f"Erreur de chargement du modèle : {e}")


class CustomerFeatures(BaseModel):
    # 9 valeurs, dans le même ordre que SAMPLE_CUSTOMER
    features: List[float] = Field(..., min_length=9, max_length=9)

    model_config = {
        "json_schema_extra": {
            "examples": [{"features": [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]}]
        }
    }


@app.get("/")
def root():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(data: CustomerFeatures):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.
    Args: features (list): les 9 caractéristiques du client.
    Returns: dict: la prédiction du modèle (1 = churn, 0 = fidèle).
    Raises: HTTPException: si une erreur survient pendant la prédiction.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        prediction = predict_customer(model, data.features)
        return {"prediction": int(prediction)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")
