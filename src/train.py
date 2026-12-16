"""Train a sensor classification model."""

import joblib

from src.config import (
    DATASET_PATH,
    MODEL_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    SESSION_COLUMN,
    TIME_COLUMN
)

from src.data_loader import load_dataset
from src.preprocessing import create_model


def train_model():

    # Step 1: Load data
    df = load_dataset(DATASET_PATH)

    # Step 2: Select normal operating data
    normal_data = df[
        df[TARGET_COLUMN] == 0
    ].copy()

    if len(normal_data) < 10:
        raise ValueError(
            "Not enough normal records to train."
        )

    # Step 3: Select sensor features
    X = normal_data[FEATURE_COLUMNS]

    # Remove features that are constant in this dataset
    active_features = [
        col for col in FEATURE_COLUMNS
        if X[col].nunique(dropna=True) > 1
    ]

    if not active_features:
        raise ValueError("No varying sensor features found.")

    X = X[active_features]

    print("\nTraining information")
    print("--------------------")
    print("Total records:", len(df))
    print("Normal records:", len(normal_data))
    print("Features:", active_features)

    # Step 4: Create model
    model = create_model()

    # Step 5: Train model
    print("\nTraining Isolation Forest...")

    model.fit(X)

    # Step 6: Training diagnostics
    predictions = model.predict(X)

    normal_count = (predictions == 1).sum()
    anomaly_count = (predictions == -1).sum()

    print("\nTraining diagnostics")
    print("--------------------")
    print("Normal-like:", normal_count)
    print("Flagged as unusual:", anomaly_count)

    # Step 7: Save model and metadata together
    bundle = {
        "model": model,
        "features": active_features,
        "model_type": "IsolationForest",
        "training_records": len(normal_data),
        "training_sessions": (
            df[SESSION_COLUMN].dropna().astype(str).unique().tolist()
            if SESSION_COLUMN in df.columns else []
        ),
        "target_column": TARGET_COLUMN
    }

    MODEL_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(bundle, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Location:", MODEL_PATH)


if __name__ == "__main__":
    train_model()
