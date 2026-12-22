"""Data loading, schema validation, cleaning, and EDA summary utilities.

This module prepares the AI4I 2020 Predictive Maintenance Dataset for training
and exploratory analysis while guarding against target leakage and schema drift.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Project root resolved relative to this file so scripts work from any CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "ai4i2020_cleaned.csv"
EDA_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "dataset_summary.json"

# Exact schema observed in UCI AI4I 2020 Predictive Maintenance Dataset (ai4i2020.csv)
EXPECTED_RAW_COLUMNS: list[str] = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

# Columns excluded from training features:
# - UDI and Product ID are row/product identifiers, not physical operating parameters.
# - TWF, HDF, PWF, OSF, RNF are specific failure-mode flags derived alongside Machine failure
#   and would introduce direct target leakage if used as model inputs.
IDENTIFIER_COLUMNS: list[str] = ["UDI", "Product ID"]
LEAKAGE_COLUMNS: list[str] = ["TWF", "HDF", "PWF", "OSF", "RNF"]

CATEGORICAL_FEATURES: list[str] = ["Type"]
NUMERIC_FEATURES: list[str] = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
# Fixed feature order shared between training and inference
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN: str = "Machine failure"

VALID_PRODUCT_TYPES: tuple[str, ...] = ("L", "M", "H")

# Physical sanity bounds (strictly physical impossibilities, not arbitrary safe ranges)
FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "Type": {
        "unit": "Category (L / M / H)",
        "description": "Product quality variant (Low, Medium, or High).",
        "allowed_values": list(VALID_PRODUCT_TYPES),
    },
    "Air temperature [K]": {
        "unit": "K (Kelvin)",
        "description": "Ambient air temperature around the machine in Kelvin.",
        "min_valid": 1.0,
        "max_valid": 1000.0,
    },
    "Process temperature [K]": {
        "unit": "K (Kelvin)",
        "description": "Operating process temperature in Kelvin.",
        "min_valid": 1.0,
        "max_valid": 1500.0,
    },
    "Rotational speed [rpm]": {
        "unit": "rpm",
        "description": "Spindle rotational speed in revolutions per minute.",
        "min_valid": 0.0,
        "max_valid": 20000.0,
    },
    "Torque [Nm]": {
        "unit": "Nm",
        "description": "Mechanical torque applied in Newton-meters.",
        "min_valid": 0.0,
        "max_valid": 1000.0,
    },
    "Tool wear [min]": {
        "unit": "min",
        "description": "Cumulative cutting tool wear duration in minutes.",
        "min_valid": 0.0,
        "max_valid": 5000.0,
    },
}


def load_raw_dataset(filepath: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw AI4I 2020 CSV dataset from disk.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the file cannot be parsed or is empty.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset file not found at '{path}'. "
            "Please download ai4i2020.csv from UCI and place it in data/raw/ai4i2020.csv."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Loaded dataset '{path}' is empty.")

    return df


def validate_dataset_schema(df: pd.DataFrame) -> None:
    """Verify that the DataFrame matches the expected AI4I 2020 column schema.

    Raises:
        TypeError: If input is not a pandas DataFrame.
        ValueError: If the DataFrame is empty, missing expected columns, or has unexpected columns.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame for schema validation.")

    if df.empty:
        raise ValueError("Dataset contains zero rows.")

    actual_columns = list(df.columns)
    missing_columns = [col for col in EXPECTED_RAW_COLUMNS if col not in actual_columns]
    unexpected_columns = [col for col in actual_columns if col not in EXPECTED_RAW_COLUMNS]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required column(s): {missing_columns}. "
            f"Expected columns: {EXPECTED_RAW_COLUMNS}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Dataset contains unexpected column(s): {unexpected_columns}. "
            f"Expected columns: {EXPECTED_RAW_COLUMNS}"
        )


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate types, remove duplicates/missing/invalid records, and return a quality report.

    Args:
        df: Raw DataFrame matching EXPECTED_RAW_COLUMNS.

    Returns:
        Tuple of (cleaned_df, quality_report).
    """
    validate_dataset_schema(df)

    cleaned = df.copy()
    initial_rows = int(len(cleaned))

    # Normalize string columns
    cleaned["Type"] = cleaned["Type"].astype(str).str.strip()
    cleaned["Product ID"] = cleaned["Product ID"].astype(str).str.strip()

    # Coerce numeric columns so malformed strings become NaN and get counted/dropped
    numeric_cols_to_coerce = ["UDI", *NUMERIC_FEATURES, TARGET_COLUMN, *LEAKAGE_COLUMNS]
    for col in numeric_cols_to_coerce:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    missing_per_column = {col: int(cleaned[col].isna().sum()) for col in EXPECTED_RAW_COLUMNS}
    rows_with_missing = int(cleaned.isna().any(axis=1).sum())
    cleaned = cleaned.dropna().copy()

    # Remove exact duplicate rows and duplicate UDI entries if present
    exact_duplicates = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().copy()

    udi_duplicates = int(cleaned.duplicated(subset=["UDI"]).sum())
    if udi_duplicates > 0:
        cleaned = cleaned.drop_duplicates(subset=["UDI"]).copy()

    # Validate domain rules
    valid_type_mask = cleaned["Type"].isin(VALID_PRODUCT_TYPES)
    valid_target_mask = cleaned[TARGET_COLUMN].isin([0, 1])
    valid_leakage_mask = np.ones(len(cleaned), dtype=bool)
    for leak_col in LEAKAGE_COLUMNS:
        valid_leakage_mask &= cleaned[leak_col].isin([0, 1])

    valid_numeric_mask = (
        (cleaned["Air temperature [K]"] > 0)
        & (cleaned["Process temperature [K]"] > 0)
        & (cleaned["Rotational speed [rpm]"] >= 0)
        & (cleaned["Torque [Nm]"] >= 0)
        & (cleaned["Tool wear [min]"] >= 0)
    )

    valid_mask = valid_type_mask & valid_target_mask & valid_leakage_mask & valid_numeric_mask
    invalid_domain_rows = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].copy()

    # Cast integer columns cleanly
    for int_col in ["UDI", TARGET_COLUMN, *LEAKAGE_COLUMNS]:
        cleaned[int_col] = cleaned[int_col].astype(int)
    cleaned["Rotational speed [rpm]"] = cleaned["Rotational speed [rpm]"].astype(float)

    cleaned = cleaned.reset_index(drop=True)

    if cleaned.empty:
        raise ValueError("No valid records remain after data cleaning.")

    quality_report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "final_rows": int(len(cleaned)),
        "rows_removed_total": int(initial_rows - len(cleaned)),
        "missing_values_per_column": missing_per_column,
        "rows_with_missing_removed": rows_with_missing,
        "exact_duplicate_rows_removed": exact_duplicates,
        "duplicate_udi_rows_removed": udi_duplicates,
        "invalid_domain_rows_removed": invalid_domain_rows,
    }
    return cleaned, quality_report


def prepare_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-free feature matrix X (in fixed column order) and target vector y."""
    validate_dataset_schema(df)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def generate_eda_summary(df: pd.DataFrame, quality_report: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute descriptive statistics and class distribution for the cleaned dataset."""
    validate_dataset_schema(df)

    total_records = int(len(df))
    failure_counts = df[TARGET_COLUMN].value_counts().to_dict()
    non_failure_count = int(failure_counts.get(0, 0))
    failure_count = int(failure_counts.get(1, 0))

    failure_modes = {col: int(df[col].sum()) for col in LEAKAGE_COLUMNS}
    type_counts = {str(k): int(v) for k, v in df["Type"].value_counts().to_dict().items()}

    numeric_stats: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        series = df[col]
        numeric_stats[col] = {
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std()), 4),
        }

    return {
        "dataset_name": "AI4I 2020 Predictive Maintenance Dataset (Synthetic)",
        "total_records": total_records,
        "total_columns": int(df.shape[1]),
        "selected_features": FEATURE_COLUMNS,
        "excluded_identifiers": IDENTIFIER_COLUMNS,
        "excluded_leakage_columns": LEAKAGE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "class_distribution": {
            "non_failure_0": non_failure_count,
            "failure_1": failure_count,
            "failure_rate_percent": round((failure_count / total_records) * 100.0, 2),
            "non_failure_rate_percent": round((non_failure_count / total_records) * 100.0, 2),
        },
        "failure_mode_counts": failure_modes,
        "product_type_counts": type_counts,
        "numeric_feature_summary": numeric_stats,
        "data_quality_report": quality_report or {},
    }


def run_data_pipeline(
    raw_path: Path | str = RAW_DATA_PATH,
    processed_path: Path | str = PROCESSED_DATA_PATH,
    summary_path: Path | str = EDA_SUMMARY_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run end-to-end data loading, schema validation, cleaning, and EDA summary export."""
    raw_df = load_raw_dataset(raw_path)
    cleaned_df, quality_report = clean_dataset(raw_df)
    summary = generate_eda_summary(cleaned_df, quality_report=quality_report)

    processed_out = Path(processed_path)
    processed_out.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_out, index=False)

    summary_out = Path(summary_path)
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return cleaned_df, summary


if __name__ == "__main__":
    cleaned_data, eda_summary = run_data_pipeline()
    print("=== Data Validation & Cleaning Complete ===")
    print(f"Cleaned dataset saved to: {PROCESSED_DATA_PATH}")
    print(f"EDA summary saved to:     {EDA_SUMMARY_PATH}")
    print(f"Records: {eda_summary['total_records']} | Columns: {eda_summary['total_columns']}")
    print(f"Class distribution: {eda_summary['class_distribution']}")
    print(f"Quality report:     {eda_summary['data_quality_report']}")
