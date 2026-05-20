"""Evaluate a saved model bundle on a dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

try:
    from .config import MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN
    from .preprocessing import clean_data, load_data, split_features_target
    from .train import evaluate_predictions
except ImportError:
    from config import MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN  # type: ignore
    from preprocessing import clean_data, load_data, split_features_target  # type: ignore
    from train import evaluate_predictions  # type: ignore


def evaluate_model(model_path: str | Path = MODEL_PATH, data_path: str | Path = RAW_DATA_PATH) -> dict:
    """Load a trained model bundle and evaluate it on a labelled CSV file."""
    bundle = joblib.load(model_path)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]

    df = clean_data(load_data(data_path))
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Evaluation data must include target column: {TARGET_COLUMN}")

    X, y = split_features_target(df)
    X_processed = preprocessor.transform(X)
    log_predictions = model.predict(X_processed)
    metrics, _ = evaluate_predictions(y, log_predictions)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the saved used-cars model.")
    parser.add_argument("--model-path", default=str(MODEL_PATH), help="Path to trained model bundle.")
    parser.add_argument("--data-path", default=str(RAW_DATA_PATH), help="Path to labelled CSV data.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = evaluate_model(args.model_path, args.data_path)
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
