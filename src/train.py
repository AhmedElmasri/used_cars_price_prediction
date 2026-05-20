"""Train the used-cars price prediction model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .config import (
        CLEAN_DATA_PATH,
        METRICS_PATH,
        MODEL_PATH,
        OUTPUTS_DIR,
        PREDICTIONS_PATH,
        FEATURE_METADATA_PATH,
        RAW_DATA_PATH,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_SIZE,
    )
    from .preprocessing import (
        FeaturePreprocessor,
        clean_data,
        load_data,
        make_train_test_split,
        split_features_target,
    )
except ImportError:
    from config import (  # type: ignore
        CLEAN_DATA_PATH,
        METRICS_PATH,
        MODEL_PATH,
        OUTPUTS_DIR,
        PREDICTIONS_PATH,
        FEATURE_METADATA_PATH,
        RAW_DATA_PATH,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_SIZE,
    )
    from preprocessing import (  # type: ignore
        FeaturePreprocessor,
        clean_data,
        load_data,
        make_train_test_split,
        split_features_target,
    )


def evaluate_predictions(y_true: pd.Series, log_predictions: np.ndarray) -> Tuple[Dict[str, float], np.ndarray]:
    """Calculate metrics on both log-price and original-price scales."""
    y_true_log = np.log(y_true)
    predictions = np.exp(log_predictions)

    metrics = {
        "r2_log_price": float(r2_score(y_true_log, log_predictions)),
        "mae_price": float(mean_absolute_error(y_true, predictions)),
        "rmse_price": float(mean_squared_error(y_true, predictions) ** 0.5),
        "r2_price": float(r2_score(y_true, predictions)),
    }
    return metrics, predictions


def train_pipeline(
    data_path: str | Path = RAW_DATA_PATH,
    model_path: str | Path = MODEL_PATH,
    clean_data_path: str | Path = CLEAN_DATA_PATH,
    metrics_path: str | Path = METRICS_PATH,
    predictions_path: str | Path = PREDICTIONS_PATH,
    feature_metadata_path: str | Path = FEATURE_METADATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, float]:
    """Run the full training pipeline and save artifacts."""
    data_path = Path(data_path)
    model_path = Path(model_path)
    clean_data_path = Path(clean_data_path)
    metrics_path = Path(metrics_path)
    predictions_path = Path(predictions_path)
    feature_metadata_path = Path(feature_metadata_path)

    for path in [model_path.parent, clean_data_path.parent, metrics_path.parent, predictions_path.parent, feature_metadata_path.parent]:
        path.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(data_path)
    cleaned_df = clean_data(raw_df)
    cleaned_df.to_csv(clean_data_path, index=False)

    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = make_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    preprocessor = FeaturePreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    model = LinearRegression(n_jobs=-1)
    model.fit(X_train_processed, np.log(y_train))

    log_predictions = model.predict(X_test_processed)
    metrics, predictions = evaluate_predictions(y_test, log_predictions)

    prediction_df = pd.DataFrame(
        {
            "actual_price": y_test.values,
            "predicted_price": predictions,
            "actual_log_price": np.log(y_test.values),
            "predicted_log_price": log_predictions,
        }
    )
    prediction_df.to_csv(predictions_path, index=False)

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    feature_metadata = {
        "target_column": TARGET_COLUMN,
        "n_rows_raw": int(len(raw_df)),
        "n_rows_cleaned": int(len(cleaned_df)),
        "n_features_after_encoding": int(X_train_processed.shape[1]),
        "feature_columns_after_encoding": list(X_train_processed.columns),
        "test_size": float(test_size),
        "random_state": int(random_state),
        "metrics": metrics,
    }
    with open(feature_metadata_path, "w", encoding="utf-8") as file:
        json.dump(feature_metadata, file, indent=4)

    model_bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "target_column": TARGET_COLUMN,
        "metrics": metrics,
    }
    joblib.dump(model_bundle, model_path)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the used-cars price prediction pipeline.")
    parser.add_argument("--data-path", default=str(RAW_DATA_PATH), help="Path to raw train.csv file.")
    parser.add_argument("--model-path", default=str(MODEL_PATH), help="Path to save the trained model bundle.")
    parser.add_argument("--clean-data-path", default=str(CLEAN_DATA_PATH), help="Path to save cleaned data.")
    parser.add_argument("--metrics-path", default=str(METRICS_PATH), help="Path to save evaluation metrics JSON.")
    parser.add_argument("--predictions-path", default=str(PREDICTIONS_PATH), help="Path to save test predictions CSV.")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="Test set size ratio.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE, help="Random state for splitting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_pipeline(
        data_path=args.data_path,
        model_path=args.model_path,
        clean_data_path=args.clean_data_path,
        metrics_path=args.metrics_path,
        predictions_path=args.predictions_path,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print("Training completed successfully.")
    print(json.dumps(metrics, indent=4))


if __name__ == "__main__":
    main()
