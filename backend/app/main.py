from math import isfinite
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict


app = FastAPI(
    title="StockSense AI API",
    description="Machine Learning API for experimental next-day stock predictions",
    version="1.1.0",
)


# Load the saved models once when the API starts.
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml" / "artifacts" / "stocksense_models.joblib"

try:
    models = joblib.load(MODEL_PATH)
    classifier = models["classifier"]
    regressor = models["regressor"]
    FEATURES = list(models["features"])
    CLASS_LABELS = models["class_labels"]
except Exception as error:
    raise RuntimeError(
        f"Could not load StockSense AI model bundle at {MODEL_PATH}: {error}"
    ) from error


class PredictionInput(BaseModel):
    # Keep the request structure clear and reject unexpected top-level fields.
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float]


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Confirm that the API started and the model bundle was loaded."""
    return {
        "status": "healthy",
        "message": "StockSense AI API is running",
        "models_loaded": True,
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Expose the model's expected feature names for integration checks."""
    return {
        "model_type": "classifier_and_regressor",
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "class_labels": CLASS_LABELS,
    }


@app.post("/predict")
def predict(data: PredictionInput) -> dict[str, Any]:
    """Return experimental next-day direction and return estimates."""
    missing_features = [name for name in FEATURES if name not in data.features]
    if missing_features:
        raise HTTPException(
            status_code=422,
            detail={"message": "Missing required features", "features": missing_features},
        )

    invalid_features = [
        name
        for name in FEATURES
        if not isfinite(data.features[name])
    ]
    if invalid_features:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Feature values must be finite numbers",
                "features": invalid_features,
            },
        )

    try:
        input_data = pd.DataFrame(
            [[data.features[name] for name in FEATURES]],
            columns=FEATURES,
        )

        direction = int(classifier.predict(input_data)[0])
        predicted_return = float(regressor.predict(input_data)[0])
        probabilities = classifier.predict_proba(input_data)[0]

        direction_probabilities = {
            CLASS_LABELS[int(label)]: float(probability)
            for label, probability in zip(classifier.classes_, probabilities)
        }

        return {
            "predicted_direction": CLASS_LABELS[direction],
            "predicted_return": predicted_return,
            "direction_probabilities": direction_probabilities,
            "note": (
                "Experimental model estimates based on historical data; "
                "not a reliable trading signal or investment advice."
            ),
        }

    except HTTPException:
        raise
    except Exception as error:
        # Keep internal implementation details out of the public API response.
        raise HTTPException(
            status_code=500,
            detail="Prediction could not be generated. Check the server logs.",
        ) from error
