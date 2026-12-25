
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# Initialize FastAPI
app = FastAPI(
    title="StockSense AI API",
    description="Machine Learning API for next-day stock predictions",
    version="1.0.0"
)


# Load trained models
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "stocksense_models.joblib"

models = joblib.load(MODEL_PATH)

classifier = models["classifier"]
regressor = models["regressor"]
FEATURES = models["features"]
CLASS_LABELS = models["class_labels"]


# Input validation
class PredictionInput(BaseModel):
    features: dict[str, float]


# Health endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "StockSense AI API is running",
        "models_loaded": True
    }


# Prediction endpoint
@app.post("/predict")
def predict(data: PredictionInput):

    missing_features = [
        feature for feature in FEATURES
        if feature not in data.features
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing_features}"
        )

    try:
        input_data = pd.DataFrame(
            [[data.features[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        direction = int(classifier.predict(input_data)[0])
        predicted_return = float(regressor.predict(input_data)[0])

        probabilities = classifier.predict_proba(input_data)[0]

        return {
            "predicted_direction": CLASS_LABELS[direction],
            "predicted_return": predicted_return,
            "direction_probabilities": {
                CLASS_LABELS[int(label)]: float(probability)
                for label, probability in zip(
                    classifier.classes_, probabilities
                )
            }
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
