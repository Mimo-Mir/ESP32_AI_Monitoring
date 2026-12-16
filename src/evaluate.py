"""Evaluate a trained sensor classification model."""

import joblib
import pandas as pd

from src.config import (
    DATASET_PATH,
    MODEL_PATH
)


def evaluate_model():

    # Load saved model
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]

    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    X = df[features]

    # Predict
    predictions = model.predict(X)

    scores = model.decision_function(X)

    results = df.copy()

    results["Anomaly_Prediction"] = [
        1 if value == -1 else 0
        for value in predictions
    ]

    results["Anomaly_Score"] = scores

    results["Model_Result"] = [
        "UNUSUAL" if value == -1
        else "NORMAL_LIKE"
        for value in predictions
    ]

    # Display results
    print("\nModel evaluation")
    print("----------------")

    print(
        results["Model_Result"].value_counts()
    )

    print("\nAnomaly score summary:")
    print(results["Anomaly_Score"].describe())

    # Save results
    output_path = "evaluation_results.csv"

    results.to_csv(
        output_path,
        index=False
    )

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    evaluate_model()
