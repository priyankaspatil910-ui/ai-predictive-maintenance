"""Inference utilities for loading the trained model and validating inputs.

Ensures that prediction inputs pass validation and match the exact feature names
and column order used during training.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_processing import (
    FEATURE_COLUMNS,
    FEATURE_METADATA,
    NUMERIC_FEATURES,
    VALID_PRODUCT_TYPES,
)
from src.train_model import METADATA_PATH, MODEL_PATH


def load_model_artifacts(
    model_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the serialized Scikit-learn pipeline and its metadata JSON."""
    m_path = Path(model_path)
    meta_path = Path(metadata_path)

    if not m_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{m_path}'. "
            "Please run 'python -m src.train_model' first."
        )
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Model metadata file not found at '{meta_path}'. "
            "Please run 'python -m src.train_model' first."
        )

    model = joblib.load(m_path)
    # Single-thread inference avoids parallel worker overhead on 1-row predictions
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        clf = model.named_steps["classifier"]
        if hasattr(clf, "n_jobs"):
            clf.n_jobs = 1
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return model, metadata


def validate_and_format_input(
    input_data: dict[str, Any],
    expected_features: list[str] | None = None,
) -> pd.DataFrame:
    """Validate a single operating-parameter dictionary and return an ordered DataFrame."""
    if not isinstance(input_data, dict):
        raise TypeError("Input parameters must be provided as a dictionary.")

    feature_order = expected_features or FEATURE_COLUMNS
    missing_keys = [feat for feat in feature_order if feat not in input_data]
    if missing_keys:
        raise ValueError(f"Missing required input parameter(s): {missing_keys}")

    unexpected_keys = [key for key in input_data if key not in feature_order]
    if unexpected_keys:
        raise ValueError(f"Unexpected input parameter(s): {unexpected_keys}")

    validated_row: dict[str, Any] = {}

    product_type = str(input_data["Type"]).strip()
    if product_type not in VALID_PRODUCT_TYPES:
        raise ValueError(
            f"Invalid product Type '{input_data['Type']}'. Must be one of {VALID_PRODUCT_TYPES}."
        )
    validated_row["Type"] = product_type

    for feat in NUMERIC_FEATURES:
        raw_val = input_data[feat]
        if isinstance(raw_val, bool):
            raise ValueError(f"Parameter '{feat}' must be a numeric value, not boolean.")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Parameter '{feat}' must be numeric (got {raw_val!r}).") from exc

        if not math.isfinite(num_val):
            raise ValueError(f"Parameter '{feat}' must be a finite number.")

        bounds = FEATURE_METADATA[feat]
        min_valid = float(bounds["min_valid"])
        max_valid = float(bounds["max_valid"])
        if num_val < min_valid or num_val > max_valid:
            raise ValueError(
                f"Parameter '{feat}' ({num_val}) is outside valid physical bounds "
                f"[{min_valid}, {max_valid}]."
            )

        validated_row[feat] = num_val

    # Build DataFrame in the exact column order saved during training
    ordered_df = pd.DataFrame([validated_row], columns=feature_order)
    return ordered_df


def get_maintenance_guidance(predicted_class: int) -> dict[str, Any]:
    """Return educational maintenance guidance strictly tied to the predicted class."""
    if predicted_class == 1:
        return {
            "status_label": "Potential Machine Failure Predicted",
            "severity": "warning",
            "summary": (
                "The model classified these operating parameters as belonging to the "
                "failure class (Class 1) based on patterns in the AI4I 2020 synthetic dataset."
            ),
            "recommended_actions": [
                "Schedule a preventive inspection of the machine before continuing heavy operation.",
                "Check cutting tool wear condition and inspect for signs of excessive wear or damage.",
                "Verify cooling and heat dissipation systems (compare air and process temperature difference).",
                "Check spindle rotational speed and mechanical torque load for abnormal mechanical strain.",
            ],
            "disclaimer": (
                "Academic prototype notice: This is a statistical estimate trained on synthetic data "
                "and must not be treated as a guaranteed real-world fault diagnosis."
            ),
        }

    return {
        "status_label": "No Failure Predicted",
        "severity": "success",
        "summary": (
            "The model classified these operating parameters as belonging to the "
            "non-failure class (Class 0) based on patterns in the AI4I 2020 synthetic dataset."
        ),
        "recommended_actions": [
            "Continue standard scheduled preventive maintenance and routine monitoring.",
            "Keep logging tool wear, temperature, speed, and torque trends over time.",
            "Do not bypass physical safety interlocks or manufacturer inspection intervals.",
        ],
        "disclaimer": (
            "Academic prototype notice: A non-failure prediction does not guarantee the machine "
            "cannot fail in a real industrial environment."
        ),
    }


def predict_machine_failure(
    input_data: dict[str, Any],
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
    model_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
) -> dict[str, Any]:
    """Validate input parameters and run binary failure prediction with probability."""
    if model is None or metadata is None:
        model, metadata = load_model_artifacts(model_path=model_path, metadata_path=metadata_path)

    expected_features = list(metadata.get("feature_columns", FEATURE_COLUMNS))
    input_df = validate_and_format_input(input_data, expected_features=expected_features)

    if list(input_df.columns) != expected_features:
        raise RuntimeError(
            f"Feature order mismatch: expected {expected_features}, got {list(input_df.columns)}."
        )

    predicted_class = int(model.predict(input_df)[0])

    failure_probability: float | None = None
    non_failure_probability: float | None = None
    if hasattr(model, "predict_proba"):
        classes = [int(c) for c in model.classes_]
        probs = model.predict_proba(input_df)[0]
        if 1 in classes:
            failure_probability = round(float(probs[classes.index(1)]), 4)
        if 0 in classes:
            non_failure_probability = round(float(probs[classes.index(0)]), 4)

    guidance = get_maintenance_guidance(predicted_class)

    return {
        "predicted_class": predicted_class,
        "predicted_label": "Failure" if predicted_class == 1 else "Non-Failure",
        "failure_probability": failure_probability,
        "non_failure_probability": non_failure_probability,
        "model_name": metadata.get("selected_model_name", "Unknown Model"),
        "feature_order": expected_features,
        "validated_inputs": input_df.iloc[0].to_dict(),
        "guidance": guidance,
    }


if __name__ == "__main__":
    sample_input = {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551.0,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0.0,
    }
    output = predict_machine_failure(sample_input)
    print("=== Sample Prediction ===")
    print(json.dumps(output, indent=2))
