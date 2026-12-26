from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Project paths:
# backend/app/ml/train_models.py -> project root is parents[3]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "Notebook" / "stocksense_features.csv"
ARTIFACT_DIR = PROJECT_ROOT / "backend" / "app" / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "stocksense_models.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"

FEATURES = ['Daily Return', 'SMA_5', 'SMA_20', 'SMA_50', 'EMA_5', 'EMA_20', 'EMA_50', 'RSI_14', 'MACD', 'MACD_Signal', 'MACD_Histogram', 'Volatility_5', 'Volatility_20', 'BB_Width', 'Return_Lag_1', 'Return_Lag_2', 'Return_Lag_3', 'Return_Lag_4', 'Return_Lag_5', 'Volume_Change_%', 'Volume_SMA_20', 'Relative_Volume', 'NIFTY Daily Return', 'NIFTY_Return_Lag_1', 'NIFTY_Volatility_20', 'Excess_Return_vs_NIFTY', 'Rolling_Beta_60']


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Feature dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values(["Symbol", "Date"]).reset_index(drop=True)

    missing_features = [column for column in FEATURES if column not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required model features: {missing_features}")

    # Build next-trading-day targets separately for each stock.
    df["Target_Next_Day_Return"] = (
        df.groupby("Symbol")["Daily Return"].shift(-1)
    )
    df["Target_Direction"] = np.where(
        df["Target_Next_Day_Return"].isna(),
        np.nan,
        (df["Target_Next_Day_Return"] > 0).astype(int),
    )

    for column in FEATURES + ["Target_Next_Day_Return", "Target_Direction"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    model_df = df.dropna(
        subset=FEATURES + ["Target_Next_Day_Return", "Target_Direction"]
    ).copy()
    model_df["Target_Direction"] = model_df["Target_Direction"].astype(int)

    if model_df.empty:
        raise ValueError("No usable training rows remain after removing missing values.")

    X = model_df[FEATURES]
    y_reg = model_df["Target_Next_Day_Return"]
    y_clf = model_df["Target_Direction"]

    if y_clf.nunique() < 2:
        raise ValueError("Classification target contains fewer than two classes.")

    # Same Random Forest configurations used in the notebook experiments.
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_split=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    regressor = RandomForestRegressor(
        n_estimators=200,
        max_depth=5,
        min_samples_split=10,
        random_state=42,
        n_jobs=-1,
    )

    # Refit final deployment models on all available labelled historical rows.
    classifier.fit(X, y_clf)
    regressor.fit(X, y_reg)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "classifier": classifier,
        "regressor": regressor,
        "features": FEATURES,
        "class_labels": {0: "Down", 1: "Up"},
        "training_rows": int(len(model_df)),
        "training_start": str(model_df["Date"].min().date()),
        "training_end": str(model_df["Date"].max().date()),
    }
    joblib.dump(bundle, MODEL_PATH)

    metadata = {
        "model_version": "1.1",
        "classifier": "RandomForestClassifier",
        "regressor": "RandomForestRegressor",
        "features": FEATURES,
        "training_rows": int(len(model_df)),
        "training_start": str(model_df["Date"].min().date()),
        "training_end": str(model_df["Date"].max().date()),
        "direction_labels": {"0": "Down", "1": "Up"},
        "note": (
            "Models refitted on all available labelled historical rows for prototype inference. "
            "Previously reported holdout metrics remain the evaluation results; these fitted "
            "artifacts are not a new independent performance evaluation."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("StockSense AI models trained and saved successfully.")
    print(f"Training rows: {len(model_df)}")
    print(f"Features: {len(FEATURES)}")
    print(f"Training dates: {metadata['training_start']} to {metadata['training_end']}")
    print(f"Direction distribution: {y_clf.value_counts().sort_index().to_dict()}")
    print(f"Model bundle: {MODEL_PATH}")
    print(f"Metadata: {METADATA_PATH}")


if __name__ == "__main__":
    main()
