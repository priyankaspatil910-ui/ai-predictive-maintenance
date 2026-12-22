"""Automated tests for dataset loading, schema validation, cleaning, and leakage prevention."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_processing import (
    EXPECTED_RAW_COLUMNS,
    FEATURE_COLUMNS,
    IDENTIFIER_COLUMNS,
    LEAKAGE_COLUMNS,
    RAW_DATA_PATH,
    clean_dataset,
    generate_eda_summary,
    load_raw_dataset,
    prepare_features_and_target,
    validate_dataset_schema,
)


def _sample_valid_dataframe() -> pd.DataFrame:
    """Create a minimal valid DataFrame matching the AI4I 2020 schema."""
    return pd.DataFrame(
        [
            {
                "UDI": 1,
                "Product ID": "M14860",
                "Type": "M",
                "Air temperature [K]": 298.1,
                "Process temperature [K]": 308.6,
                "Rotational speed [rpm]": 1551,
                "Torque [Nm]": 42.8,
                "Tool wear [min]": 0,
                "Machine failure": 0,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
            {
                "UDI": 2,
                "Product ID": "L47181",
                "Type": "L",
                "Air temperature [K]": 302.5,
                "Process temperature [K]": 311.2,
                "Rotational speed [rpm]": 1320,
                "Torque [Nm]": 62.4,
                "Tool wear [min]": 215,
                "Machine failure": 1,
                "TWF": 1,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            },
        ]
    )


def test_load_raw_dataset_missing_file(tmp_path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(missing)


def test_raw_dataset_exists_and_matches_schema() -> None:
    df = load_raw_dataset(RAW_DATA_PATH)
    validate_dataset_schema(df)
    assert list(df.columns) == EXPECTED_RAW_COLUMNS
    assert len(df) == 10000


def test_validate_schema_rejects_missing_column() -> None:
    df = _sample_valid_dataframe().drop(columns=["Torque [Nm]"])
    with pytest.raises(ValueError, match="missing required column"):
        validate_dataset_schema(df)


def test_validate_schema_rejects_unexpected_column() -> None:
    df = _sample_valid_dataframe()
    df["ExtraColumn"] = 123
    with pytest.raises(ValueError, match="unexpected column"):
        validate_dataset_schema(df)


def test_validate_schema_rejects_empty_dataframe() -> None:
    df = _sample_valid_dataframe().iloc[0:0]
    with pytest.raises(ValueError, match="zero rows"):
        validate_dataset_schema(df)


def test_clean_dataset_removes_duplicates_missing_and_invalid_rows() -> None:
    base = _sample_valid_dataframe()
    bad_rows = pd.DataFrame(
        [
            # Duplicate of row 1
            base.iloc[0].to_dict(),
            # Missing torque
            {**base.iloc[0].to_dict(), "UDI": 3, "Torque [Nm]": None},
            # Invalid product type
            {**base.iloc[0].to_dict(), "UDI": 4, "Type": "X"},
            # Negative rotational speed
            {**base.iloc[0].to_dict(), "UDI": 5, "Rotational speed [rpm]": -50},
            # Non-positive Kelvin temperature
            {**base.iloc[0].to_dict(), "UDI": 6, "Air temperature [K]": 0.0},
        ]
    )
    dirty_df = pd.concat([base, bad_rows], ignore_index=True)

    cleaned, report = clean_dataset(dirty_df)
    assert len(cleaned) == 2
    assert report["rows_removed_total"] == 5
    assert report["rows_with_missing_removed"] == 1


def test_prepare_features_and_target_prevents_leakage_and_preserves_order() -> None:
    df = _sample_valid_dataframe()
    X, y = prepare_features_and_target(df)

    assert list(X.columns) == FEATURE_COLUMNS
    for col in IDENTIFIER_COLUMNS + LEAKAGE_COLUMNS:
        assert col not in X.columns
    assert list(y) == [0, 1]


def test_generate_eda_summary_counts() -> None:
    df = _sample_valid_dataframe()
    summary = generate_eda_summary(df)
    assert summary["total_records"] == 2
    assert summary["class_distribution"]["non_failure_0"] == 1
    assert summary["class_distribution"]["failure_1"] == 1
    assert summary["class_distribution"]["failure_rate_percent"] == 50.0
