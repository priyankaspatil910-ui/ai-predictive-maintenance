"""Industrial fleet, alert, maintenance history, and analytics state service.

Combines clearly labelled sample industrial machine metadata with real failure-risk
predictions from the trained AI4I 2020 Random Forest pipeline (when available).
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.predict import load_model_artifacts, predict_machine_failure
from src.train_model import METADATA_PATH, MODEL_PATH


def risk_category_from_probability(prob: float | None, predicted_class: int) -> str:
    """Map model probability/class to a UI display risk category."""
    if prob is None:
        return "High" if predicted_class == 1 else "Low"
    if prob >= 0.75:
        return "Critical"
    if prob >= 0.50:
        return "High"
    if prob >= 0.25:
        return "Medium"
    return "Low"


def status_from_risk(risk_category: str) -> str:
    """Map risk category to operating status label (Healthy / Warning / Critical)."""
    if risk_category in ("Critical", "High"):
        return "Critical"
    if risk_category == "Medium":
        return "Warning"
    return "Healthy"


def health_score_from_probability(prob: float | None, predicted_class: int) -> int:
    """Convert model failure probability into a 0-100 health score for display."""
    if prob is None:
        return 35 if predicted_class == 1 else 90
    return max(0, min(100, int(round((1.0 - prob) * 100))))


_ARTIFACT_CACHE: tuple[Any, dict[str, Any]] | None = None


def get_cached_ml_artifacts() -> tuple[Any | None, dict[str, Any] | None]:
    """Safely load and cache trained model artifacts if present on disk."""
    global _ARTIFACT_CACHE
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        return None, None
    if _ARTIFACT_CACHE is None:
        _ARTIFACT_CACHE = load_model_artifacts(MODEL_PATH, METADATA_PATH)
    return _ARTIFACT_CACHE


def score_machine_with_model(
    machine: dict[str, Any],
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Update a machine dictionary with live ML failure risk, health score, and status."""
    scored = dict(machine)
    if model is None or metadata is None:
        model, metadata = get_cached_ml_artifacts()

    if model is not None and metadata is not None:
        payload = {
            "Type": scored["quality_type"],
            "Air temperature [K]": float(scored["air_temp_k"]),
            "Process temperature [K]": float(scored["process_temp_k"]),
            "Rotational speed [rpm]": float(scored["rotational_speed_rpm"]),
            "Torque [Nm]": float(scored["torque_nm"]),
            "Tool wear [min]": float(scored["tool_wear_min"]),
        }
        result = predict_machine_failure(payload, model=model, metadata=metadata)
        prob = result["failure_probability"]
        pred_class = int(result["predicted_class"])
        risk_cat = risk_category_from_probability(prob, pred_class)
        scored["failure_probability"] = prob if prob is not None else (0.75 if pred_class == 1 else 0.05)
        scored["predicted_class"] = pred_class
        scored["risk_category"] = risk_cat
        scored["status"] = status_from_risk(risk_cat)
        scored["health_score"] = health_score_from_probability(prob, pred_class)
        scored["prediction_source"] = f"Live ML Model ({result['model_name']})"
    else:
        # Clearly marked demonstration fallback when model artifact is missing
        prob = float(scored.get("demo_failure_prob", 0.12))
        pred_class = 1 if prob >= 0.5 else 0
        risk_cat = risk_category_from_probability(prob, pred_class)
        scored["failure_probability"] = prob
        scored["predicted_class"] = pred_class
        scored["risk_category"] = risk_cat
        scored["status"] = status_from_risk(risk_cat)
        scored["health_score"] = health_score_from_probability(prob, pred_class)
        scored["prediction_source"] = "Demonstration Mode (Model Not Loaded)"

    return scored


def _initial_sample_machines() -> list[dict[str, Any]]:
    """Return realistic sample industrial fleet machines (clearly labelled demo data)."""
    raw_machines = [
        {
            "machine_id": "MCH-101",
            "name": "CNC Milling Center Alpha",
            "machine_type": "CNC Milling",
            "quality_type": "M",
            "air_temp_k": 298.4,
            "process_temp_k": 308.8,
            "rotational_speed_rpm": 1540.0,
            "torque_nm": 41.2,
            "tool_wear_min": 42.0,
            "vibration_mm_s": 2.1,
            "pressure_bar": 6.4,
            "operating_hours": 1420,
            "last_maintenance_date": "2026-11-18",
            "next_maintenance_date": "2026-12-20",
            "demo_failure_prob": 0.04,
        },
        {
            "machine_id": "MCH-102",
            "name": "Hydraulic Press Unit B2",
            "machine_type": "Hydraulic Press",
            "quality_type": "L",
            "air_temp_k": 303.6,
            "process_temp_k": 311.7,
            "rotational_speed_rpm": 1295.0,
            "torque_nm": 66.8,
            "tool_wear_min": 218.0,
            "vibration_mm_s": 6.8,
            "pressure_bar": 8.9,
            "operating_hours": 3210,
            "last_maintenance_date": "2026-09-28",
            "next_maintenance_date": "2026-12-08",
            "demo_failure_prob": 0.86,
        },
        {
            "machine_id": "MCH-103",
            "name": "Spindle Turning Lathe L3",
            "machine_type": "CNC Lathe",
            "quality_type": "H",
            "air_temp_k": 299.1,
            "process_temp_k": 309.5,
            "rotational_speed_rpm": 1680.0,
            "torque_nm": 34.5,
            "tool_wear_min": 65.0,
            "vibration_mm_s": 1.9,
            "pressure_bar": 6.1,
            "operating_hours": 980,
            "last_maintenance_date": "2026-11-24",
            "next_maintenance_date": "2026-12-28",
            "demo_failure_prob": 0.03,
        },
        {
            "machine_id": "MCH-104",
            "name": "Rotary Air Compressor C1",
            "machine_type": "Compressor",
            "quality_type": "L",
            "air_temp_k": 302.9,
            "process_temp_k": 311.1,
            "rotational_speed_rpm": 1350.0,
            "torque_nm": 54.0,
            "tool_wear_min": 182.0,
            "vibration_mm_s": 4.9,
            "pressure_bar": 7.8,
            "operating_hours": 2640,
            "last_maintenance_date": "2026-10-14",
            "next_maintenance_date": "2026-12-10",
            "demo_failure_prob": 0.41,
        },
        {
            "machine_id": "MCH-105",
            "name": "Precision Grinder G4",
            "machine_type": "Surface Grinder",
            "quality_type": "M",
            "air_temp_k": 297.9,
            "process_temp_k": 308.3,
            "rotational_speed_rpm": 1610.0,
            "torque_nm": 36.8,
            "tool_wear_min": 28.0,
            "vibration_mm_s": 1.6,
            "pressure_bar": 5.8,
            "operating_hours": 760,
            "last_maintenance_date": "2026-11-29",
            "next_maintenance_date": "2027-01-05",
            "demo_failure_prob": 0.02,
        },
        {
            "machine_id": "MCH-106",
            "name": "Heavy Gearbox Assembly X7",
            "machine_type": "Industrial Gearbox",
            "quality_type": "L",
            "air_temp_k": 303.4,
            "process_temp_k": 311.4,
            "rotational_speed_rpm": 1245.0,
            "torque_nm": 69.2,
            "tool_wear_min": 232.0,
            "vibration_mm_s": 7.4,
            "pressure_bar": 9.2,
            "operating_hours": 3590,
            "last_maintenance_date": "2026-09-12",
            "next_maintenance_date": "2026-12-07",
            "demo_failure_prob": 0.91,
        },
        {
            "machine_id": "MCH-107",
            "name": "Automated Drilling Cell D2",
            "machine_type": "Drilling Station",
            "quality_type": "M",
            "air_temp_k": 300.6,
            "process_temp_k": 310.3,
            "rotational_speed_rpm": 1465.0,
            "torque_nm": 47.9,
            "tool_wear_min": 145.0,
            "vibration_mm_s": 3.4,
            "pressure_bar": 6.9,
            "operating_hours": 1890,
            "last_maintenance_date": "2026-11-02",
            "next_maintenance_date": "2026-12-14",
            "demo_failure_prob": 0.19,
        },
        {
            "machine_id": "MCH-108",
            "name": "Conveyor Drive Motor M8",
            "machine_type": "Drive Motor",
            "quality_type": "H",
            "air_temp_k": 298.8,
            "process_temp_k": 309.1,
            "rotational_speed_rpm": 1590.0,
            "torque_nm": 38.4,
            "tool_wear_min": 52.0,
            "vibration_mm_s": 2.0,
            "pressure_bar": 6.0,
            "operating_hours": 1150,
            "last_maintenance_date": "2026-11-21",
            "next_maintenance_date": "2026-12-27",
            "demo_failure_prob": 0.04,
        },
    ]
    model, metadata = get_cached_ml_artifacts()
    return [score_machine_with_model(m, model=model, metadata=metadata) for m in raw_machines]


def _initial_sample_alerts(machines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create initial maintenance alerts derived from the sample fleet."""
    now = datetime(2026, 12, 6, 11, 45)
    alerts = [
        {
            "alert_id": "ALT-201",
            "machine_id": "MCH-106",
            "machine_name": "Heavy Gearbox Assembly X7",
            "description": "High torque (69.2 Nm) and advanced tool wear (232 min) detected by ML risk check.",
            "severity": "Critical",
            "timestamp": (now - timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M"),
            "recommended_action": "Stop heavy load cycle, inspect gear teeth/tool wear, and verify lubrication.",
            "status": "Active",
        },
        {
            "alert_id": "ALT-202",
            "machine_id": "MCH-102",
            "machine_name": "Hydraulic Press Unit B2",
            "description": "Elevated thermal & torque profile indicates high failure probability.",
            "severity": "Critical",
            "timestamp": (now - timedelta(hours=1, minutes=40)).strftime("%Y-%m-%d %H:%M"),
            "recommended_action": "Schedule immediate preventive inspection and check hydraulic cooling loop.",
            "status": "Active",
        },
        {
            "alert_id": "ALT-203",
            "machine_id": "MCH-104",
            "machine_name": "Rotary Air Compressor C1",
            "description": "Elevated tool wear (182 min) and narrowing air-process temperature differential.",
            "severity": "Warning",
            "timestamp": (now - timedelta(hours=4, minutes=15)).strftime("%Y-%m-%d %H:%M"),
            "recommended_action": "Inspect heat dissipation fins and schedule wear-part replacement.",
            "status": "Acknowledged",
        },
        {
            "alert_id": "ALT-204",
            "machine_id": "MCH-107",
            "machine_name": "Automated Drilling Cell D2",
            "description": "Routine tool wear threshold approaching inspection window (145 min).",
            "severity": "Warning",
            "timestamp": (now - timedelta(days=1, hours=2)).strftime("%Y-%m-%d %H:%M"),
            "recommended_action": "Inspect drill bit condition during next shift changeover.",
            "status": "Active",
        },
        {
            "alert_id": "ALT-205",
            "machine_id": "MCH-101",
            "machine_name": "CNC Milling Center Alpha",
            "description": "Scheduled monthly calibration check completed within nominal range.",
            "severity": "Info",
            "timestamp": (now - timedelta(days=2, hours=5)).strftime("%Y-%m-%d %H:%M"),
            "recommended_action": "No urgent action; continue standard monitoring.",
            "status": "Resolved",
        },
    ]
    # Keep alerts aligned with known machine IDs
    known_ids = {m["machine_id"] for m in machines}
    return [a for a in alerts if a["machine_id"] in known_ids]


def _initial_maintenance_history() -> list[dict[str, Any]]:
    """Create initial sample maintenance history logs."""
    return [
        {
            "record_id": "MNT-301",
            "machine_id": "MCH-105",
            "machine_name": "Precision Grinder G4",
            "maintenance_date": "2026-11-29",
            "maintenance_type": "Preventive",
            "issue_detected": "Scheduled wheel dressing & coolant flush",
            "action_taken": "Dressed grinding wheel, flushed coolant reservoir, verified alignment",
            "technician": "A. Sharma",
            "status": "Completed",
            "downtime_hours": 1.5,
        },
        {
            "record_id": "MNT-302",
            "machine_id": "MCH-103",
            "machine_name": "Spindle Turning Lathe L3",
            "maintenance_date": "2026-11-24",
            "maintenance_type": "Preventive",
            "issue_detected": "Minor spindle vibration drift during high-RPM cycle",
            "action_taken": "Balanced chuck assembly and lubricated spindle bearings",
            "technician": "R. Verma",
            "status": "Completed",
            "downtime_hours": 2.0,
        },
        {
            "record_id": "MNT-303",
            "machine_id": "MCH-108",
            "machine_name": "Conveyor Drive Motor M8",
            "maintenance_date": "2026-11-21",
            "maintenance_type": "Predictive Inspection",
            "issue_detected": "Elevated current draw logged during shift check",
            "action_taken": "Tightened drive belt tension and cleaned motor cooling vents",
            "technician": "K. Nair",
            "status": "Completed",
            "downtime_hours": 1.0,
        },
        {
            "record_id": "MNT-304",
            "machine_id": "MCH-101",
            "machine_name": "CNC Milling Center Alpha",
            "maintenance_date": "2026-11-18",
            "maintenance_type": "Preventive",
            "issue_detected": "Routine 1,400-hour tool holder & axis check",
            "action_taken": "Replaced worn carbide inserts and recalibrated Z-axis zero",
            "technician": "A. Sharma",
            "status": "Completed",
            "downtime_hours": 2.5,
        },
        {
            "record_id": "MNT-305",
            "machine_id": "MCH-104",
            "machine_name": "Rotary Air Compressor C1",
            "maintenance_date": "2026-10-14",
            "maintenance_type": "Corrective",
            "issue_detected": "Clogged intake filter causing higher process temperature",
            "action_taken": "Replaced intake air filter and cleaned heat exchanger fins",
            "technician": "S. Patel",
            "status": "Completed",
            "downtime_hours": 4.0,
        },
        {
            "record_id": "MNT-306",
            "machine_id": "MCH-102",
            "machine_name": "Hydraulic Press Unit B2",
            "maintenance_date": "2026-09-28",
            "maintenance_type": "Corrective",
            "issue_detected": "Torque spike & seal wear on main cylinder",
            "action_taken": "Replaced primary hydraulic seal kit and topped up hydraulic fluid",
            "technician": "R. Verma",
            "status": "Completed",
            "downtime_hours": 6.5,
        },
        {
            "record_id": "MNT-307",
            "machine_id": "MCH-106",
            "machine_name": "Heavy Gearbox Assembly X7",
            "maintenance_date": "2026-12-07",
            "maintenance_type": "Predictive Inspection",
            "issue_detected": "Model flagged high failure risk due to torque & tool wear",
            "action_taken": "Scheduled urgent inspection and insert replacement",
            "technician": "K. Nair",
            "status": "Scheduled",
            "downtime_hours": 3.0,
        },
    ]


def _initial_recent_predictions(machines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Seed initial recent predictions for the Dashboard summary table."""
    now = datetime(2026, 12, 6, 11, 50)
    samples = []
    for idx, m in enumerate(machines[:4]):
        action = (
            "Schedule immediate inspection"
            if m["risk_category"] in ("Critical", "High")
            else ("Monitor closely & plan service" if m["risk_category"] == "Medium" else "Continue normal operation")
        )
        samples.append(
            {
                "Timestamp": (now - timedelta(minutes=15 * (idx + 1))).strftime("%Y-%m-%d %H:%M:%S"),
                "Machine": f"{m['machine_id']} - {m['name']}",
                "Product Type": m["quality_type"],
                "Air Temp [K]": m["air_temp_k"],
                "Process Temp [K]": m["process_temp_k"],
                "Speed [rpm]": m["rotational_speed_rpm"],
                "Torque [Nm]": m["torque_nm"],
                "Tool Wear [min]": m["tool_wear_min"],
                "Predicted Class": "Failure" if m["predicted_class"] == 1 else "Non-Failure",
                "Failure Probability": f"{m['failure_probability'] * 100:.2f}%",
                "Risk Category": m["risk_category"],
                "Recommended Action": action,
                "Model": m["prediction_source"],
            }
        )
    return samples


def init_app_state(session_state: Any, force_reset: bool = False) -> None:
    """Initialize all application session collections cleanly."""
    if force_reset or "machines" not in session_state:
        machines = _initial_sample_machines()
        session_state["machines"] = machines
        session_state["alerts"] = _initial_sample_alerts(machines)
        session_state["maintenance_history"] = _initial_maintenance_history()
        session_state["prediction_history"] = _initial_recent_predictions(machines)

    if "alerts" not in session_state:
        session_state["alerts"] = _initial_sample_alerts(session_state["machines"])
    if "maintenance_history" not in session_state:
        session_state["maintenance_history"] = _initial_maintenance_history()
    if "prediction_history" not in session_state:
        session_state["prediction_history"] = []
    if "current_page" not in session_state:
        session_state["current_page"] = "Dashboard"
    if "dark_mode" not in session_state:
        session_state["dark_mode"] = False
    if "global_search" not in session_state:
        session_state["global_search"] = ""
    if "selected_machine_id" not in session_state:
        session_state["selected_machine_id"] = None


def generate_machine_sensor_trend(machine: dict[str, Any], points: int = 14) -> pd.DataFrame:
    """Generate deterministic simulated sensor trend points around a machine's current reading.

    Clearly labelled in the UI as simulated demonstration trend data.
    """
    seed = sum(ord(ch) for ch in machine["machine_id"])
    rng = np.random.default_rng(seed)
    dates = [
        (datetime(2026, 12, 6) - timedelta(days=(points - 1 - i))).strftime("%Y-%m-%d")
        for i in range(points)
    ]
    base_temp = float(machine["process_temp_k"])
    base_vib = float(machine["vibration_mm_s"])
    base_torque = float(machine["torque_nm"])

    temp_series = np.round(base_temp + rng.normal(0, 0.45, points) + np.linspace(-0.5, 0.3, points), 2)
    vib_series = np.round(np.clip(base_vib + rng.normal(0, 0.25, points) + np.linspace(-0.3, 0.25, points), 0.2, 20.0), 2)
    torque_series = np.round(np.clip(base_torque + rng.normal(0, 1.8, points), 5.0, 95.0), 2)

    return pd.DataFrame(
        {
            "Date": dates,
            "Process Temp [K]": temp_series,
            "Vibration [mm/s]": vib_series,
            "Torque [Nm]": torque_series,
        }
    )


def compute_dashboard_kpis(
    machines: list[dict[str, Any]],
    alerts: list[dict[str, Any]],
) -> dict[str, int]:
    """Compute summary KPI counts from live session machines and alerts."""
    total_machines = len(machines)
    healthy = sum(1 for m in machines if m["status"] == "Healthy")
    at_risk = sum(1 for m in machines if m["status"] in ("Warning", "Critical"))
    critical_alerts = sum(
        1 for a in alerts if a["severity"] == "Critical" and a["status"] != "Resolved"
    )
    upcoming_maintenance = sum(
        1 for m in machines if m["status"] in ("Warning", "Critical")
    )
    return {
        "total_machines": total_machines,
        "healthy_machines": healthy,
        "machines_at_risk": at_risk,
        "critical_alerts": critical_alerts,
        "upcoming_maintenance": upcoming_maintenance,
    }


def add_machine_record(session_state: Any, new_machine: dict[str, Any]) -> dict[str, Any]:
    """Validate, score with ML model, and add a new machine to session state."""
    existing_ids = {m["machine_id"] for m in session_state["machines"]}
    if new_machine["machine_id"] in existing_ids:
        raise ValueError(f"Machine ID '{new_machine['machine_id']}' already exists.")
    scored = score_machine_with_model(new_machine)
    session_state["machines"].append(scored)
    return scored


def update_machine_record(session_state: Any, machine_id: str, updated_fields: dict[str, Any]) -> dict[str, Any]:
    """Update an existing machine record and re-score with ML model."""
    for idx, machine in enumerate(session_state["machines"]):
        if machine["machine_id"] == machine_id:
            merged = deepcopy(machine)
            merged.update(updated_fields)
            scored = score_machine_with_model(merged)
            session_state["machines"][idx] = scored
            return scored
    raise KeyError(f"Machine ID '{machine_id}' not found.")


def delete_machine_record(session_state: Any, machine_id: str) -> None:
    """Delete a machine and clear detail selection if it was active."""
    session_state["machines"] = [
        m for m in session_state["machines"] if m["machine_id"] != machine_id
    ]
    if session_state.get("selected_machine_id") == machine_id:
        session_state["selected_machine_id"] = None


def update_alert_status(session_state: Any, alert_id: str, new_status: str) -> None:
    """Update alert status (Active / Acknowledged / Resolved)."""
    if new_status not in ("Active", "Acknowledged", "Resolved"):
        raise ValueError(f"Unsupported alert status: {new_status}")
    for alert in session_state["alerts"]:
        if alert["alert_id"] == alert_id:
            alert["status"] = new_status
            return
    raise KeyError(f"Alert ID '{alert_id}' not found.")


def add_maintenance_record(session_state: Any, record: dict[str, Any]) -> dict[str, Any]:
    """Add a validated maintenance record to session history."""
    next_num = 301 + len(session_state["maintenance_history"])
    entry = {"record_id": f"MNT-{next_num}", **record}
    session_state["maintenance_history"].insert(0, entry)
    return entry
