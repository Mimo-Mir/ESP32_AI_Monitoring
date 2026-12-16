"""Load labeled sensor data."""

import pandas as pd

from src.config import (
    DATASET_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN
)


def load_dataset(file_path=DATASET_PATH):

    print("\nLoading dataset...")

    df = pd.read_csv(file_path)

    print("Dataset loaded successfully")

    print("Shape:", df.shape)

    # Check required columns
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Convert model features to numeric
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN], errors="coerce"
    )

    # Remove records without valid labels
    df = df.dropna(subset=[TARGET_COLUMN])

    print("\nDataset information:")
    print(df.info())

    print("\nLabel distribution:")
    print(df[TARGET_COLUMN].value_counts())

    return df
