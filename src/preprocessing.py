"""Data loading, cleaning, feature engineering, and transformation utilities."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

try:
    from .config import (
        DIRTY_NUMERIC_COLUMNS,
        DROP_COLUMNS,
        NOMINAL_COLUMNS,
        NUMERICAL_COLUMNS,
        ORDINAL_COLUMNS,
        OWNER_TYPE_MAPPING,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_SIZE,
    )
except ImportError:  # Allows running files directly from src/ if needed.
    from config import (  # type: ignore
        DIRTY_NUMERIC_COLUMNS,
        DROP_COLUMNS,
        NOMINAL_COLUMNS,
        NUMERICAL_COLUMNS,
        ORDINAL_COLUMNS,
        OWNER_TYPE_MAPPING,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_SIZE,
    )


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    return pd.read_csv(path)


def _extract_first_number(value: object) -> float:
    """Extract the first numeric token from values such as '18.2 kmpl' or '998 CC'."""
    if pd.isna(value):
        return np.nan
    value_str = str(value).strip()
    if value_str.lower().startswith("null"):
        return np.nan
    try:
        return float(value_str.split()[0])
    except (ValueError, IndexError):
        return np.nan


def clean_data(df: pd.DataFrame, drop_target_na: bool = True) -> pd.DataFrame:
    """
    Clean the raw used-cars dataset using the same core logic as the notebook.

    Steps:
    - Remove duplicate rows.
    - Drop New_Price because it has a high missing-value ratio.
    - Remove missing values required for modeling.
    - Convert Mileage, Engine, and Power from text-with-units into numeric values.
    - Create Brand from the first token of Name.
    - Replace Name with the first two tokens to reduce cardinality.
    """
    df = df.copy()
    df.drop_duplicates(inplace=True)

    existing_drop_columns = [col for col in DROP_COLUMNS if col in df.columns]
    if existing_drop_columns:
        df.drop(columns=existing_drop_columns, inplace=True)

    # Convert unit-based numeric columns before dropping NA so strings like "null bhp"
    # are converted into NaN and removed consistently.
    for col in DIRTY_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = df[col].apply(_extract_first_number)

    required_columns = [col for col in df.columns if col != TARGET_COLUMN]
    if drop_target_na and TARGET_COLUMN in df.columns:
        required_columns.append(TARGET_COLUMN)
    df.dropna(subset=required_columns, inplace=True)

    if "Name" in df.columns:
        df["Brand"] = df["Name"].apply(lambda x: str(x).split()[0])
        df["Name"] = df["Name"].apply(lambda x: " ".join(str(x).split()[:2]))

    return df.reset_index(drop=True)


@dataclass
class BinaryFeatureEncoder:
    """
    Lightweight binary encoder for categorical columns.

    It mirrors the notebook's use of category_encoders.BinaryEncoder while keeping
    this project runnable with only pandas, numpy, and scikit-learn.
    """

    cols: Iterable[str]
    mappings: Dict[str, Dict[object, int]] = field(default_factory=dict)
    n_bits: Dict[str, int] = field(default_factory=dict)
    output_columns_: List[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame) -> "BinaryFeatureEncoder":
        X = X.copy()
        for col in self.cols:
            if col not in X.columns:
                continue
            values = pd.Series(X[col].unique()).dropna().tolist()
            self.mappings[col] = {value: idx + 1 for idx, value in enumerate(values)}
            max_code = max(len(values), 1)
            self.n_bits[col] = max(1, len(format(max_code, "b")))
        transformed = self.transform(X)
        self.output_columns_ = transformed.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        encoded_parts: List[pd.DataFrame] = []

        for col in self.cols:
            if col not in X.columns or col not in self.mappings:
                continue

            mapping = self.mappings[col]
            bit_count = self.n_bits[col]
            codes = X[col].map(mapping).fillna(0).astype(int)

            bit_data = {}
            for bit_idx in range(bit_count):
                shift = bit_count - bit_idx - 1
                bit_data[f"{col}_{bit_idx}"] = ((codes // (2**shift)) % 2).astype(int)
            encoded_parts.append(pd.DataFrame(bit_data, index=X.index))
            X.drop(columns=[col], inplace=True)

        if encoded_parts:
            X = pd.concat([X] + encoded_parts, axis=1)

        # Preserve training-time column order during inference/evaluation.
        if self.output_columns_:
            for col in self.output_columns_:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.output_columns_]

        return X


@dataclass
class FeaturePreprocessor:
    """Fit/transform object for the used-cars feature matrix."""

    scaler: RobustScaler = field(default_factory=RobustScaler)
    binary_encoder: BinaryFeatureEncoder = field(
        default_factory=lambda: BinaryFeatureEncoder(cols=NOMINAL_COLUMNS)
    )
    feature_columns_: List[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame) -> "FeaturePreprocessor":
        X_work = X.copy()
        self.scaler.fit(X_work[NUMERICAL_COLUMNS])
        X_work[NUMERICAL_COLUMNS] = self.scaler.transform(X_work[NUMERICAL_COLUMNS])
        X_work = self._encode_ordinal(X_work)
        self.binary_encoder.fit(X_work)
        transformed = self.binary_encoder.transform(X_work)
        self.feature_columns_ = transformed.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_work = X.copy()
        X_work[NUMERICAL_COLUMNS] = self.scaler.transform(X_work[NUMERICAL_COLUMNS])
        X_work = self._encode_ordinal(X_work)
        transformed = self.binary_encoder.transform(X_work)

        for col in self.feature_columns_:
            if col not in transformed.columns:
                transformed[col] = 0
        transformed = transformed[self.feature_columns_]
        return transformed

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self.fit(X)
        return self.transform(X)

    @staticmethod
    def _encode_ordinal(X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in ORDINAL_COLUMNS:
            if col in X.columns:
                X[col] = X[col].map(OWNER_TYPE_MAPPING)
        return X


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned dataframe into features and target."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create train/test split using the notebook's split settings."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
