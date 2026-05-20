"""Streamlit web application for Used Cars Price Prediction.

Run from the project root with:
    streamlit run src/app.py
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Make sure the project root is importable when this file is executed by Streamlit.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from src.config import FEATURE_METADATA_PATH, MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN
    from src.preprocessing import clean_data
except ImportError:  # Fallback for direct execution from inside the src folder.
    from config import FEATURE_METADATA_PATH, MODEL_PATH, RAW_DATA_PATH, TARGET_COLUMN  # type: ignore
    from preprocessing import clean_data  # type: ignore


REQUIRED_INPUT_COLUMNS = [
    "Name",
    "Location",
    "Year",
    "Kilometers_Driven",
    "Fuel_Type",
    "Transmission",
    "Owner_Type",
    "Mileage",
    "Engine",
    "Power",
    "Seats",
]


@st.cache_resource(show_spinner=False)
def load_model_bundle(model_path: str | Path = MODEL_PATH) -> Dict[str, Any]:
    """Load the saved model bundle from disk."""
    return joblib.load(model_path)


@st.cache_data(show_spinner=False)
def load_reference_data(data_path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the training data to populate dropdowns and sensible defaults."""
    if Path(data_path).exists():
        return pd.read_csv(data_path)
    return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_metadata(metadata_path: str | Path = FEATURE_METADATA_PATH) -> Dict[str, Any]:
    """Load saved feature metadata and metrics if available."""
    metadata_path = Path(metadata_path)
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def get_sorted_unique(df: pd.DataFrame, column: str, fallback: List[Any]) -> List[Any]:
    """Return sorted unique values from a column, or fallback values if unavailable."""
    if column in df.columns:
        values = df[column].dropna().astype(str).unique().tolist()
        if values:
            return sorted(values)
    return fallback


def get_numeric_default(df: pd.DataFrame, column: str, fallback: float) -> float:
    """Return a robust numeric default from the reference dataset."""
    if column in df.columns:
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        if not values.empty:
            return float(values.median())
    return fallback


def make_prediction(input_df: pd.DataFrame, model_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Apply the same cleaning, preprocessing, and prediction logic used by inference.py."""
    model = model_bundle["model"]
    preprocessor = model_bundle["preprocessor"]

    cleaned_df = clean_data(input_df, drop_target_na=False)
    if cleaned_df.empty:
        raise ValueError(
            "No valid rows remained after cleaning. Check missing values and required input columns."
        )

    features_df = cleaned_df.drop(columns=[TARGET_COLUMN], errors="ignore")
    processed_features = preprocessor.transform(features_df)
    log_predictions = model.predict(processed_features)
    predicted_prices = np.exp(log_predictions)

    result_df = cleaned_df.copy()
    result_df["predicted_price"] = predicted_prices
    return result_df


def build_single_input_form(reference_df: pd.DataFrame) -> pd.DataFrame | None:
    """Render the single-prediction form and return one input row when submitted."""
    locations = get_sorted_unique(
        reference_df,
        "Location",
        ["Ahmedabad", "Bangalore", "Chennai", "Coimbatore", "Delhi", "Hyderabad", "Jaipur", "Kochi", "Kolkata", "Mumbai", "Pune"],
    )
    fuel_types = get_sorted_unique(reference_df, "Fuel_Type", ["CNG", "Diesel", "Electric", "LPG", "Petrol"])
    transmissions = get_sorted_unique(reference_df, "Transmission", ["Automatic", "Manual"])
    owner_types = get_sorted_unique(reference_df, "Owner_Type", ["First", "Second", "Third", "Fourth & Above"])

    year_default = int(get_numeric_default(reference_df, "Year", 2015))
    km_default = int(get_numeric_default(reference_df, "Kilometers_Driven", 50000))
    seats_default = int(get_numeric_default(reference_df, "Seats", 5))

    st.subheader("Single Car Prediction")
    st.caption("Enter the car details, then click Predict Price. The output is in the same price unit as the dataset, which is typically INR lakhs.")

    with st.form("single_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Car name", value="Maruti Swift VDI")
            location = st.selectbox("Location", locations, index=locations.index("Mumbai") if "Mumbai" in locations else 0)
            year = st.number_input("Year", min_value=1990, max_value=2030, value=year_default, step=1)
            kilometers_driven = st.number_input(
                "Kilometers driven", min_value=0, max_value=1_000_000, value=km_default, step=1000
            )
            fuel_type = st.selectbox("Fuel type", fuel_types, index=fuel_types.index("Diesel") if "Diesel" in fuel_types else 0)
            transmission = st.selectbox(
                "Transmission", transmissions, index=transmissions.index("Manual") if "Manual" in transmissions else 0
            )

        with col2:
            owner_type = st.selectbox("Owner type", owner_types, index=owner_types.index("First") if "First" in owner_types else 0)
            mileage = st.number_input("Mileage", min_value=0.0, max_value=60.0, value=18.0, step=0.1, help="Numeric value only, for example 18.5")
            engine = st.number_input("Engine CC", min_value=0.0, max_value=8000.0, value=1200.0, step=50.0)
            power = st.number_input("Power BHP", min_value=0.0, max_value=1000.0, value=90.0, step=5.0)
            seats = st.number_input("Seats", min_value=1, max_value=20, value=seats_default, step=1)

        submitted = st.form_submit_button("Predict Price", use_container_width=True)

    if not submitted:
        return None

    return pd.DataFrame(
        [
            {
                "Name": name,
                "Location": location,
                "Year": int(year),
                "Kilometers_Driven": int(kilometers_driven),
                "Fuel_Type": fuel_type,
                "Transmission": transmission,
                "Owner_Type": owner_type,
                "Mileage": float(mileage),
                "Engine": float(engine),
                "Power": float(power),
                "Seats": int(seats),
            }
        ]
    )


def render_batch_prediction(model_bundle: Dict[str, Any]) -> None:
    """Render batch CSV upload prediction UI."""
    st.subheader("Batch Prediction from CSV")
    st.write("Upload a CSV file containing the same feature columns used in training.")

    with st.expander("Required columns"):
        st.code(", ".join(REQUIRED_INPUT_COLUMNS), language="text")

    uploaded_file = st.file_uploader("Upload input CSV", type=["csv"])
    if uploaded_file is None:
        return

    input_df = pd.read_csv(uploaded_file)
    st.write("Preview of uploaded data")
    st.dataframe(input_df.head(10), use_container_width=True)

    missing_columns = [col for col in REQUIRED_INPUT_COLUMNS if col not in input_df.columns]
    if missing_columns:
        st.error("Missing required columns: " + ", ".join(missing_columns))
        return

    if st.button("Run Batch Prediction", use_container_width=True):
        try:
            result_df = make_prediction(input_df, model_bundle)
        except Exception as exc:  # Streamlit should show a useful message instead of crashing.
            st.error(f"Prediction failed: {exc}")
            return

        dropped_rows = len(input_df) - len(result_df)
        st.success(f"Prediction completed for {len(result_df)} row(s).")
        if dropped_rows > 0:
            st.warning(f"{dropped_rows} row(s) were removed during cleaning because of missing or invalid values.")

        st.dataframe(result_df.head(20), use_container_width=True)

        csv_buffer = io.StringIO()
        result_df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download Predictions CSV",
            data=csv_buffer.getvalue().encode("utf-8"),
            file_name="used_car_price_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


def render_model_info(metadata: Dict[str, Any], model_bundle: Dict[str, Any], reference_df: pd.DataFrame) -> None:
    """Render model metrics and project information."""
    st.subheader("Model Information")

    metrics = metadata.get("metrics") or model_bundle.get("metrics", {})
    if metrics:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("R² Log Price", f"{metrics.get('r2_log_price', 0):.3f}")
        col2.metric("MAE Price", f"{metrics.get('mae_price', 0):.3f}")
        col3.metric("RMSE Price", f"{metrics.get('rmse_price', 0):.3f}")
        col4.metric("R² Price", f"{metrics.get('r2_price', 0):.3f}")
    else:
        st.info("No saved metrics were found. Train the model first using `python -m src.train`.")

    st.markdown("### Training Data Summary")
    if not reference_df.empty:
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{len(reference_df):,}")
        col2.metric("Columns", f"{reference_df.shape[1]:,}")
        col3.metric("Target", TARGET_COLUMN)
        st.dataframe(reference_df.head(10), use_container_width=True)
    else:
        st.warning("Reference training data was not found at `data/raw/train.csv`.")

    st.markdown("### Run Commands")
    st.code(
        "pip install -r requirements.txt\n"
        "python -m src.train\n"
        "streamlit run src/app.py",
        language="bash",
    )


def main() -> None:
    st.set_page_config(
        page_title="Used Cars Price Prediction",
        page_icon="🚗",
        layout="wide",
    )

    st.title("🚗 Used Cars Price Prediction")
    st.write(
        "A Streamlit interface for the production-style ML pipeline. "
        "The app uses the saved preprocessing object and trained Linear Regression model."
    )

    if not Path(MODEL_PATH).exists():
        st.error("The trained model file was not found. Run `python -m src.train` first, then restart the app.")
        st.stop()

    model_bundle = load_model_bundle(MODEL_PATH)
    reference_df = load_reference_data(RAW_DATA_PATH)
    metadata = load_metadata(FEATURE_METADATA_PATH)

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Choose page",
            ["Single Prediction", "Batch Prediction", "Model Info"],
        )
        st.divider()
        st.caption("Model file")
        st.code(str(MODEL_PATH.relative_to(PROJECT_ROOT)), language="text")

    if page == "Single Prediction":
        input_df = build_single_input_form(reference_df)
        if input_df is not None:
            try:
                result_df = make_prediction(input_df, model_bundle)
                predicted_price = float(result_df["predicted_price"].iloc[0])
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

            st.success("Prediction completed successfully.")
            st.metric("Predicted Price", f"{predicted_price:.2f} Lakhs")
            st.dataframe(result_df, use_container_width=True)

    elif page == "Batch Prediction":
        render_batch_prediction(model_bundle)

    else:
        render_model_info(metadata, model_bundle, reference_df)


if __name__ == "__main__":
    main()
