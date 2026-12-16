"""Preprocess sensor data for model training and inference."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest

from src.config import (
    RANDOM_STATE,
    N_ESTIMATORS,
    CONTAMINATION
)


def create_model():

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "isolation_forest",
            IsolationForest(
                n_estimators=N_ESTIMATORS,
                contamination=CONTAMINATION,
                random_state=RANDOM_STATE
            )
        )
    ])

    return model
