from math import isfinite
from datetime import datetime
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
PREDICTION_HISTORY_PATH = BASE_DIR / "ml" / "artifacts" / "prediction_history.csv"
MODEL_VERSION = str(models.get("model_version", "1.1")) if "models" in globals() else "1.1"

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
    symbol: str | None = None
    prediction_date: str | None = None
    previous_close: float | None = None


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


PREDICTION_HISTORY_COLUMNS = [
    "Prediction_ID", "Prediction_Date", "Target_Date", "Symbol",
    "Previous_Close", "Predicted_Return", "Predicted_Close",
    "Predicted_Direction", "Up_Probability", "Down_Probability",
    "Actual_Close", "Actual_Return", "Actual_Direction",
    "Absolute_Error", "Direction_Correct", "Model_Version", "Status",
]


def log_prediction(
    symbol: str,
    prediction_date: str,
    previous_close: float,
    predicted_return: float,
    predicted_direction: str,
    direction_probabilities: dict[str, float],
) -> bool:
    """Save one prospective prediction per symbol/date/model version."""
    parsed_date = pd.to_datetime(prediction_date, errors="coerce")
    if pd.isna(parsed_date):
        raise ValueError("prediction_date must be a valid date.")

    if not isfinite(previous_close) or previous_close <= 0:
        raise ValueError("previous_close must be a finite positive number.")

    PREDICTION_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    prediction_id = f"{symbol.upper()}|{parsed_date.date().isoformat()}|{MODEL_VERSION}"

    if PREDICTION_HISTORY_PATH.exists():
        history = pd.read_csv(PREDICTION_HISTORY_PATH)
        # Ensure older files gain any columns introduced by this logger.
        for column in PREDICTION_HISTORY_COLUMNS:
            if column not in history.columns:
                history[column] = pd.NA
        history = history[PREDICTION_HISTORY_COLUMNS]
        if history["Prediction_ID"].astype(str).eq(prediction_id).any():
            return False
    else:
        history = pd.DataFrame(columns=PREDICTION_HISTORY_COLUMNS)

    predicted_close = previous_close * (1 + predicted_return / 100)
    record = {
        "Prediction_ID": prediction_id,
        "Prediction_Date": parsed_date.date().isoformat(),
        "Target_Date": pd.NA,
        "Symbol": symbol.upper(),
        "Previous_Close": previous_close,
        "Predicted_Return": predicted_return,
        "Predicted_Close": predicted_close,
        "Predicted_Direction": predicted_direction,
        "Up_Probability": direction_probabilities.get("Up"),
        "Down_Probability": direction_probabilities.get("Down"),
        "Actual_Close": pd.NA,
        "Actual_Return": pd.NA,
        "Actual_Direction": pd.NA,
        "Absolute_Error": pd.NA,
        "Direction_Correct": pd.NA,
        "Model_Version": MODEL_VERSION,
        "Status": "Pending",
    }
    history = pd.concat([history, pd.DataFrame([record])], ignore_index=True)
    history.to_csv(PREDICTION_HISTORY_PATH, index=False)
    return True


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

        predicted_direction = CLASS_LABELS[direction]
        prediction_logged = False
        if data.symbol and data.prediction_date and data.previous_close is not None:
            try:
                prediction_logged = log_prediction(
                    symbol=data.symbol,
                    prediction_date=data.prediction_date,
                    previous_close=float(data.previous_close),
                    predicted_return=predicted_return,
                    predicted_direction=predicted_direction,
                    direction_probabilities=direction_probabilities,
                )
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error

        return {
            "predicted_direction": predicted_direction,
            "predicted_return": predicted_return,
            "direction_probabilities": direction_probabilities,
            "prediction_logged": prediction_logged,
            "prediction_log_status": (
                "saved" if prediction_logged else
                "already_exists" if data.symbol and data.prediction_date and data.previous_close is not None
                else "metadata_not_provided"
            ),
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
