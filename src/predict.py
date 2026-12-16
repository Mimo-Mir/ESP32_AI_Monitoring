"""Run predictions with a trained sensor classification model."""

import argparse
import joblib
import pandas as pd

from src.config import MODEL_PATH


def predict_condition(input_file):

    # Load saved model
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]

    # Load new sensor data
    df = pd.read_csv(input_file)

    missing = [
        col for col in features
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = df[features]

    # Predict
    predictions = model.predict(X)

    scores = model.decision_function(X)

    df["Anomaly_Prediction"] = [
        1 if value == -1 else 0
        for value in predictions
    ]

    df["Anomaly_Score"] = scores

    df["Machine_Condition"] = [
        "UNUSUAL" if value == -1
        else "NORMAL_LIKE"
        for value in predictions
    ]

    # Save output
    df.to_csv("predictions.csv", index=False)

    print("\nPrediction results:")
    print(
        df[
            [
                "Anomaly_Prediction",
                "Anomaly_Score",
                "Machine_Condition"
            ]
        ]
    )

    print("\nSaved predictions.csv")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        required=True,
        help="Path to new sensor CSV"
    )

    args = parser.parse_args()

    predict_condition(args.data)
