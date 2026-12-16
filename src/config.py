"""Project configuration."""

from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"

# Dataset and model locations
DATASET_PATH = DATA_DIR / "sensor_data_labeled.csv"
MODEL_PATH = MODEL_DIR / "machine_condition_model.joblib"

# Target and metadata columns
TARGET_COLUMN = "Abnormal_Label"
SESSION_COLUMN = "Session_ID"
TIME_COLUMN = "Time_s"

# Current sensor features
FEATURE_COLUMNS = [
    "Temperature_C",
    "Humidity_pct",
    "Piezo_Max",
    "Piezo_RMS_ADC",
    "Piezo_Zero_Count",
    "Current_RMS_ADC"
]

# Model configuration
RANDOM_STATE = 42
N_ESTIMATORS = 300

# Sensitivity setting, not actual machine failure rate
CONTAMINATION = 0.05
