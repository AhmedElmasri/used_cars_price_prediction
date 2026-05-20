"""Batch inference for used-cars price prediction."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from .config import MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN
    from .preprocessing import clean_data, load_data
except ImportError:
    from config import MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN  # type: ignore
    from preprocessing import clean_data, load_data  # type: ignore


def predict_prices(
    input_path: str | Path = RAW_DATA_PATH,
    model_path: str | Path = MODEL_PATH,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Predict prices for a CSV file and optionally save the result."""
    bundle = joblib.load(model_path)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]

    raw_df = load_data(input_path)
    cleaned_df = clean_data(raw_df, drop_target_na=False)

    features_df = cleaned_df.drop(columns=[TARGET_COLUMN], errors="ignore")
    X_processed = preprocessor.transform(features_df)
    log_predictions = model.predict(X_processed)
    predictions = np.exp(log_predictions)

    result_df = cleaned_df.copy()
    result_df["predicted_price"] = predictions

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(output_path, index=False)

    return result_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch prediction for used-cars prices.")
    parser.add_argument("--input-path", default=str(RAW_DATA_PATH), help="Path to CSV file for prediction.")
    parser.add_argument("--model-path", default=str(MODEL_PATH), help="Path to trained model bundle.")
    parser.add_argument("--output-path", default="outputs/predictions.csv", help="Path to save prediction CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_df = predict_prices(args.input_path, args.model_path, args.output_path)
    print(f"Prediction completed successfully. Rows predicted: {len(result_df)}")
    print(f"Saved predictions to: {args.output_path}")


if __name__ == "__main__":
    main()
