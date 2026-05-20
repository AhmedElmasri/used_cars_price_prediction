# Used Cars Price Prediction - Production Pipeline

## Project Overview

This project predicts used-car prices using the workflow from the original Jupyter Notebook. The notebook code was reorganized into a clean, modular, command-line runnable machine learning pipeline.

The pipeline includes:

- Raw data loading
- Data cleaning
- Feature engineering
- Train/test splitting
- Numerical feature scaling
- Ordinal and binary categorical encoding
- Linear Regression model training on `log(Price)`
- Model evaluation
- Batch prediction/inference
- A Streamlit web application for single-car and batch predictions
- Saving trained model, cleaned data, metrics, and prediction outputs

The main modeling logic follows the original notebook. Structural changes were made only to make the project cleaner, reusable, and easier to run.

## Dataset Description

The project uses `train.csv`, which contains used-car listing data. The target column is:

- `Price`: used-car price

Main input columns include:

- `Name`
- `Location`
- `Year`
- `Kilometers_Driven`
- `Fuel_Type`
- `Transmission`
- `Owner_Type`
- `Mileage`
- `Engine`
- `Power`
- `Seats`
- `New_Price`

During cleaning, `New_Price` is removed because it contains many missing values. The columns `Mileage`, `Engine`, and `Power` are converted from text values with units into numeric values.

## Project Structure

```text
used_cars_price_prediction_pipeline/
│
├── data/
│   ├── raw/
│   │   └── train.csv
│   └── clean/
│       └── cleaned_df.csv
│
├── metadata/
│
├── models/
│   └── linear_regression_model.joblib
│
├── notebooks/
│   └── Used_Cars_Price_Prediction.ipynb
│
├── outputs/
│   ├── metrics.json
│   ├── test_predictions.csv
│   ├── predictions.csv
│   ├── missing_values.csv
│   ├── raw_data_summary.csv
│   └── cleaned_data_summary.csv
│
├── src/
│   ├── __init__.py
│   ├── app.py                  # Streamlit web app
│   ├── config.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── preprocessing.py
│   └── train.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation Steps

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate the virtual environment.

On Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

3. Install requirements:

```bash
pip install -r requirements.txt
```

## How to Run the Pipeline

Run all commands from the project root folder.

### 1. Train the model

```bash
python -m src.train
```

### 2. Generate EDA summary outputs

```bash
python -m src.eda --data-path data/raw/train.csv --output-dir outputs
```

### 3. Evaluate the saved model

```bash
python -m src.evaluate --model-path models/linear_regression_model.joblib --data-path data/raw/train.csv
```

### 4. Run batch prediction/inference from the command line

```bash
python -m src.inference --input-path data/raw/train.csv --model-path models/linear_regression_model.joblib --output-path outputs/predictions.csv
```

### 5. Run the Streamlit web app

```bash
streamlit run src/app.py
```

The Streamlit app supports:

- Single used-car price prediction through an input form
- Batch prediction through CSV upload
- Model metrics and training-data preview
- Downloadable prediction results

## Expected Outputs

After running training, the following files are created or updated:

- `data/clean/cleaned_df.csv`: cleaned dataset after preprocessing and feature engineering
- `models/linear_regression_model.joblib`: trained model bundle, including model and preprocessing objects
- `outputs/metrics.json`: evaluation metrics
- `outputs/test_predictions.csv`: actual vs predicted prices for the test split
- `metadata/feature_metadata.json`: encoded feature names, row counts, split settings, and saved metrics
- `outputs/missing_values.csv`, `outputs/raw_data_summary.csv`, and `outputs/cleaned_data_summary.csv`: optional EDA summaries

After running inference:

- `outputs/predictions.csv`: input rows with an additional `predicted_price` column
- Streamlit batch prediction download: uploaded rows with an additional `predicted_price` column

## Notes

- The model is trained using Linear Regression on `log(Price)`, as done in the notebook.
- Predicted values are converted back to the original price scale using the exponential function.
- A lightweight internal binary encoder is included in `src/preprocessing.py` so the project can run without requiring the external `category_encoders` package.
- The original notebook is kept in the `notebooks/` folder for reference only. The production pipeline should be run from the `src/` modules.
- The Streamlit app is saved in `src/app.py` and should be launched with `streamlit run src/app.py`.
