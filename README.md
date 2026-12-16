# ESP32 AI Machine Monitoring

An offline Python pipeline for exploring machine-condition monitoring with sensor readings collected by an ESP32. It trains an Isolation Forest on normal operating readings and flags readings that differ from that baseline.

> **Prototype, not a validated fault detector.** The included dataset has 185 readings from one session, and every `Abnormal_Label` is `0` (normal). The model has not been validated against known faults or independent test data. Its `contamination=0.05` setting is a sensitivity parameter, not a measured machine failure rate.

## What this project does

- Loads sensor readings from CSV.
- Trains a scikit-learn `IsolationForest` using rows labeled normal (`Abnormal_Label == 0`).
- Evaluates and predicts unusual readings, writing results to CSV.

This repository contains the Python analysis pipeline, not ESP32 firmware or a live sensor connection. Export readings to CSV before using the scripts.

## Sensor inputs

The configured model features are:

| CSV column | Measurement |
| --- | --- |
| `Temperature_C` | Temperature |
| `Humidity_pct` | Relative humidity |
| `Piezo_Max` | Maximum piezoelectric sensor reading |
| `Piezo_RMS_ADC` | Piezoelectric RMS reading |
| `Piezo_Zero_Count` | Piezoelectric zero-crossing count |
| `Current_RMS_ADC` | Current sensor RMS reading |

The project describes a DHT11, piezoelectric sensor, and ZMCT103C as its intended sensor sources. These columns and model settings are defined in [`src/config.py`](src/config.py). During training, constant feature columns are excluded; prediction input must include the features retained in the trained model.

## Requirements

- Python 3.9 or newer
- Dependencies listed in [`requirements.txt`](requirements.txt)

## Setup

From the repository root:

```shell
python -m venv .venv
```

Activate the environment:

```shell
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install dependencies:

```shell
python -m pip install -r requirements.txt
```

## Train the model

Place the labeled training file at `data/sensor_data_labeled.csv`. It must contain all configured feature columns and the `Abnormal_Label` target column; normal rows use label `0`.

```shell
python -m src.train
```

Training saves a model bundle to `models/machine_condition_model.joblib`. The bundle is generated locally and is intentionally not tracked in Git; run training before evaluation or prediction.

## Evaluate

```shell
python -m src.evaluate
```

Evaluation runs predictions on the configured dataset and writes `evaluation_results.csv` in the current working directory. This is a descriptive output on the supplied data, not a held-out validation score.

## Predict from a CSV

Create a CSV with the model's required feature columns, then run:

```shell
python -m src.predict --data data/new_readings.csv
```

Predictions are written to `predictions.csv` in the current working directory. `Anomaly_Prediction` is `1` for an unusual reading and `0` for a normal-like reading; `Machine_Condition` contains the corresponding text label, and `Anomaly_Score` contains the model's decision score.

## Repository layout

```text
data/
  sensor_data_labeled.csv  # Included labeled sensor readings
models/                    # Locally generated model bundle (gitignored)
src/
  config.py                # Paths, model settings, and feature columns
  data_loader.py           # Dataset loading and basic validation
  preprocessing.py         # Imputation and Isolation Forest pipeline
  train.py                 # Model training and serialization
  evaluate.py              # Evaluation output generation
  predict.py               # Prediction from a new CSV
requirements.txt
```

## Limitations and next steps

- The included data contains no abnormal examples, so it cannot establish fault-detection accuracy, recall, or false-alarm rates.
- The current data represents one session; test with multiple independent sessions and known normal and abnormal operating conditions before drawing conclusions.
- Changing sensor features or their units requires updating `src/config.py` and retraining the model.
- The model scores unusualness relative to the normal training data; it does not identify a fault type or diagnose a machine failure.
