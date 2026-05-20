"""Project configuration constants."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEAN_DATA_DIR = DATA_DIR / "clean"
MODELS_DIR = PROJECT_ROOT / "models"
METADATA_DIR = PROJECT_ROOT / "metadata"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RAW_DATA_PATH = RAW_DATA_DIR / "train.csv"
CLEAN_DATA_PATH = CLEAN_DATA_DIR / "cleaned_df.csv"
MODEL_PATH = MODELS_DIR / "linear_regression_model.joblib"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"
PREDICTIONS_PATH = OUTPUTS_DIR / "test_predictions.csv"
FEATURE_METADATA_PATH = METADATA_DIR / "feature_metadata.json"

TARGET_COLUMN = "Price"
DROP_COLUMNS = ["New_Price"]
DIRTY_NUMERIC_COLUMNS = ["Mileage", "Engine", "Power"]
NUMERICAL_COLUMNS = ["Year", "Kilometers_Driven", "Mileage", "Engine", "Power", "Seats"]

# This list follows the original notebook logic. Power is included here after scaling,
# because the notebook applied BinaryEncoder to this column as part of nominal features.
NOMINAL_COLUMNS = ["Name", "Location", "Fuel_Type", "Transmission", "Power", "Brand"]
ORDINAL_COLUMNS = ["Owner_Type"]
OWNER_TYPE_MAPPING = {
    "First": 3,
    "Second": 2,
    "Third": 1,
    "Fourth & Above": 0,
}

TEST_SIZE = 0.25
RANDOM_STATE = 1
