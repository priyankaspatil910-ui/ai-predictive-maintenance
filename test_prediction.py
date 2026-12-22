"""Automated tests for model training, serialization, inference, history, and UI startup."""

from __future__ import annotations

import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import app as streamlit_app
from src.data_processing import FEATURE_COLUMNS, RAW_DATA_PATH, run_data_pipeline
from src.predict import (
    load_model_artifacts,
    predict_machine_failure,
    validate_and_format_input,
)
from src.train_model import (
    EVAL_RESULTS_PATH,
    METADATA_PATH,
    MODEL_PATH,
    train_and_evaluate,
)


def _valid_input() -> dict[str, object]:
    return {
        "Type": "M",
        "Air temperature [K]": 298.1,
        "Process temperature [K]": 308.6,
        "Rotational speed [rpm]": 1551.0,
        "Torque [Nm]": 42.8,
        "Tool wear [min]": 0.0,
    }


def test_validate_and_format_input_preserves_feature_order() -> None:
    # Deliberately pass keys in shuffled order
    shuffled = {
        "Tool wear [min]": 10.0,
        "Torque [Nm]": 40.0,
        "Type": "L",
        "Process temperature [K]": 309.0,
        "Air temperature [K]": 299.0,
        "Rotational speed [rpm]": 1500.0,
    }
    formatted = validate_and_format_input(shuffled)
    assert list(formatted.columns) == FEATURE_COLUMNS
    assert formatted.iloc[0]["Type"] == "L"


@pytest.mark.parametrize(
    "bad_override",
    [
        {"Type": "Z"},
        {"Air temperature [K]": -5.0},
        {"Process temperature [K]": 0.0},
        {"Rotational speed [rpm]": -100.0},
        {"Torque [Nm]": -1.0},
        {"Tool wear [min]": -0.5},
        {"Torque [Nm]": "invalid"},
        {"Torque [Nm]": True},
        {"Torque [Nm]": float("nan")},
    ],
)
def test_validate_and_format_input_rejects_invalid_values(bad_override: dict[str, object]) -> None:
    payload = _valid_input()
    payload.update(bad_override)
    with pytest.raises(ValueError):
        validate_and_format_input(payload)


def test_validate_and_format_input_rejects_missing_and_extra_keys() -> None:
    payload = _valid_input()
    del payload["Torque [Nm]"]
    with pytest.raises(ValueError, match="Missing required input"):
        validate_and_format_input(payload)

    extra_payload = _valid_input()
    extra_payload["TWF"] = 0
    with pytest.raises(ValueError, match="Unexpected input"):
        validate_and_format_input(extra_payload)


def test_training_serialization_and_roundtrip_in_temp_dir(tmp_path) -> None:
    cleaned_csv = tmp_path / "cleaned.csv"
    summary_json = tmp_path / "summary.json"
    model_file = tmp_path / "model.joblib"
    metadata_file = tmp_path / "metadata.json"
    eval_file = tmp_path / "eval.json"

    run_data_pipeline(
        raw_path=RAW_DATA_PATH,
        processed_path=cleaned_csv,
        summary_path=summary_json,
    )
    eval_results = train_and_evaluate(
        data_path=cleaned_csv,
        raw_path=RAW_DATA_PATH,
        model_path=model_file,
        metadata_path=metadata_file,
        eval_results_path=eval_file,
    )

    assert eval_results["serialization_verified"] is True
    assert model_file.exists()
    assert metadata_file.exists()
    assert eval_file.exists()

    model, metadata = load_model_artifacts(model_file, metadata_file)
    assert metadata["feature_columns"] == FEATURE_COLUMNS

    result = predict_machine_failure(_valid_input(), model=model, metadata=metadata)
    assert result["predicted_class"] in (0, 1)
    assert result["predicted_label"] in ("Failure", "Non-Failure")
    assert result["feature_order"] == FEATURE_COLUMNS
    assert result["failure_probability"] is not None
    assert result["non_failure_probability"] is not None
    assert math.isclose(
        result["failure_probability"] + result["non_failure_probability"],
        1.0,
        abs_tol=1e-3,
    )


def test_saved_production_model_artifacts_and_class_mapping() -> None:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists() or not EVAL_RESULTS_PATH.exists():
        pytest.skip("Saved production artifacts have not been generated yet.")

    model, metadata = load_model_artifacts(MODEL_PATH, METADATA_PATH)
    assert metadata["feature_columns"] == FEATURE_COLUMNS

    loaded = joblib.load(MODEL_PATH)
    sample_df = validate_and_format_input(_valid_input(), expected_features=metadata["feature_columns"])
    direct_pred = int(loaded.predict(sample_df)[0])
    direct_probs = loaded.predict_proba(sample_df)[0]
    classes = [int(c) for c in loaded.classes_]

    result = predict_machine_failure(_valid_input(), model=model, metadata=metadata)
    assert result["predicted_class"] == direct_pred
    expected_label = "Failure" if direct_pred == 1 else "Non-Failure"
    assert result["predicted_label"] == expected_label
    assert math.isclose(
        result["failure_probability"],
        float(direct_probs[classes.index(1)]),
        abs_tol=1e-4,
    )
    assert np.isfinite(result["failure_probability"])


def test_prediction_history_helpers() -> None:
    session: dict[str, list] = {}
    streamlit_app.init_session_history(session)
    assert session["prediction_history"] == []

    sample_result = {
        "predicted_class": 0,
        "predicted_label": "Non-Failure",
        "failure_probability": 0.045,
        "non_failure_probability": 0.955,
        "model_name": "Random Forest Classifier (Balanced)",
        "validated_inputs": _valid_input(),
    }
    streamlit_app.record_prediction_in_history(session, sample_result, timestamp="2026-12-06 11:30:00")
    assert len(session["prediction_history"]) == 1
    assert session["prediction_history"][0]["Predicted Class"] == "Non-Failure"
    assert session["prediction_history"][0]["Failure Probability"] == "4.50%"

    streamlit_app.clear_prediction_history(session)
    assert session["prediction_history"] == []


def test_fleet_service_crud_and_kpis() -> None:
    from src.services.fleet_service import (
        add_machine_record,
        add_maintenance_record,
        compute_dashboard_kpis,
        delete_machine_record,
        init_app_state,
        update_alert_status,
        update_machine_record,
    )

    state: dict[str, object] = {}
    init_app_state(state)
    initial_count = len(state["machines"])
    assert initial_count >= 6

    added = add_machine_record(
        state,
        {
            "machine_id": "MCH-999",
            "name": "Test Spindle Unit",
            "machine_type": "CNC Milling",
            "quality_type": "M",
            "air_temp_k": 298.5,
            "process_temp_k": 309.0,
            "rotational_speed_rpm": 1520.0,
            "torque_nm": 41.0,
            "tool_wear_min": 20.0,
            "vibration_mm_s": 2.0,
            "pressure_bar": 6.2,
            "operating_hours": 100,
            "last_maintenance_date": "2026-12-01",
            "next_maintenance_date": "2026-12-30",
        },
    )
    assert added["machine_id"] == "MCH-999"
    assert 0 <= added["health_score"] <= 100
    assert len(state["machines"]) == initial_count + 1

    updated = update_machine_record(state, "MCH-999", {"torque_nm": 68.0, "tool_wear_min": 225.0})
    assert updated["torque_nm"] == 68.0

    delete_machine_record(state, "MCH-999")
    assert len(state["machines"]) == initial_count

    first_alert_id = state["alerts"][0]["alert_id"]
    update_alert_status(state, first_alert_id, "Acknowledged")
    assert state["alerts"][0]["status"] == "Acknowledged"

    rec = add_maintenance_record(
        state,
        {
            "machine_id": "MCH-101",
            "machine_name": "CNC Milling Center Alpha",
            "maintenance_date": "2026-12-06",
            "maintenance_type": "Preventive",
            "issue_detected": "Routine inspection",
            "action_taken": "Cleaned and lubricated",
            "technician": "Test Tech",
            "status": "Completed",
            "downtime_hours": 1.0,
        },
    )
    assert rec["record_id"].startswith("MNT-")
    kpis = compute_dashboard_kpis(state["machines"], state["alerts"])
    assert kpis["total_machines"] == initial_count


def test_streamlit_app_startup_and_navigation() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception

    # Navigate through all 7 sidebar pages via sidebar navigation buttons
    for nav_label in [
        "Machine Monitoring",
        "AI Predictions",
        "Maintenance Alerts",
        "Maintenance History",
        "Reports and Analytics",
        "Settings",
        "Dashboard",
    ]:
        nav_btns = [b for b in at.sidebar.button if nav_label in b.label]
        assert len(nav_btns) == 1, f"Expected sidebar button for {nav_label}"
        nav_btns[0].click().run()
        assert not at.exception, f"Exception on page {nav_label}: {at.exception}"

    # Navigate to AI Predictions, submit prediction form, and verify history updates
    pred_nav = [b for b in at.sidebar.button if "AI Predictions" in b.label][0]
    pred_nav.click().run()
    assert not at.exception

    initial_hist_len = len(at.session_state["prediction_history"])
    predict_btns = [b for b in at.button if "Predict Failure" in b.label]
    assert len(predict_btns) == 1
    predict_btns[0].click().run()
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == initial_hist_len + 1
