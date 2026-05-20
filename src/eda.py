"""Generate lightweight exploratory data analysis outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from .config import OUTPUTS_DIR, RAW_DATA_PATH
    from .preprocessing import clean_data, load_data
except ImportError:
    from config import OUTPUTS_DIR, RAW_DATA_PATH  # type: ignore
    from preprocessing import clean_data, load_data  # type: ignore


def generate_eda_outputs(
    data_path: str | Path = RAW_DATA_PATH,
    output_dir: str | Path = OUTPUTS_DIR,
) -> dict:
    """Create basic EDA CSV files for the raw and cleaned dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_data(data_path)
    cleaned_df = clean_data(raw_df)

    missing_values = raw_df.isna().sum().reset_index()
    missing_values.columns = ["column", "missing_values"]
    missing_values["missing_percentage"] = (missing_values["missing_values"] / len(raw_df) * 100).round(2)

    raw_summary = raw_df.describe(include="all").transpose().reset_index().rename(columns={"index": "column"})
    cleaned_summary = cleaned_df.describe(include="all").transpose().reset_index().rename(columns={"index": "column"})

    missing_path = output_dir / "missing_values.csv"
    raw_summary_path = output_dir / "raw_data_summary.csv"
    cleaned_summary_path = output_dir / "cleaned_data_summary.csv"

    missing_values.to_csv(missing_path, index=False)
    raw_summary.to_csv(raw_summary_path, index=False)
    cleaned_summary.to_csv(cleaned_summary_path, index=False)

    return {
        "missing_values": str(missing_path),
        "raw_data_summary": str(raw_summary_path),
        "cleaned_data_summary": str(cleaned_summary_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate EDA summary outputs.")
    parser.add_argument("--data-path", default=str(RAW_DATA_PATH), help="Path to raw CSV file.")
    parser.add_argument("--output-dir", default=str(OUTPUTS_DIR), help="Directory to save EDA outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_eda_outputs(data_path=args.data_path, output_dir=args.output_dir)
    print("EDA outputs generated successfully:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")


if __name__ == "__main__":
    main()
