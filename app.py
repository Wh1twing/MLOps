import os
from typing import List

import mlflow
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main import MODEL_PATH
from model_pipeline import load_model, predict_customer

# URI du serveur MLflow (définie dans docker-compose). Si absente, MLflow est désactivé.
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI")
# Évite de bloquer l'API si le serveur MLflow est lent ou indisponible
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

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
            "examples": [{"features": [500, 1, 55, 2, 125510.82, 1, 1, 0, 79084.10]}]
        }
    }


def log_prediction(features, prediction):
    """Envoyer la prédiction au serveur MLflow (sans jamais casser l'API)."""
    if not MLFLOW_URI:
        return
    try:
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("churn-api")
        with mlflow.start_run(run_name="predict"):
            mlflow.log_param("features", str(features))
            mlflow.log_metric("prediction", prediction)
    except Exception as e:
        print(f"MLflow indisponible : {e}")


@app.get("/")
def root():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "mlflow_enabled": MLFLOW_URI is not None,
    }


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
        prediction = int(predict_customer(model, data.features))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")
    log_prediction(data.features, prediction)
    return {"prediction": prediction}
