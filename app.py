"""Main entrypoint for the AI-Based Predictive Maintenance System for Industries."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.services.fleet_service import init_app_state
from src.ui.navbar import render_navbar
from src.ui.pages.alerts import render_alerts_page
from src.ui.pages.dashboard import render_dashboard_page
from src.ui.pages.history import render_history_page
from src.ui.pages.monitoring import render_monitoring_page
from src.ui.pages.predictions import render_predictions_page
from src.ui.pages.reports import render_reports_page
from src.ui.pages.settings import render_settings_page
from src.ui.sidebar import render_sidebar
from src.ui.styles import inject_custom_css


def init_session_history(session_state: Any) -> None:
    """Ensure prediction history exists in session state."""
    if "prediction_history" not in session_state:
        session_state["prediction_history"] = []


def record_prediction_in_history(
    session_state: Any,
    prediction_result: dict[str, Any],
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Append a prediction result with timestamp and inputs to session history."""
    init_session_history(session_state)
    ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inputs = prediction_result["validated_inputs"]
    entry = {
        "Timestamp": ts,
        "Product Type": inputs["Type"],
        "Air Temp [K]": inputs["Air temperature [K]"],
        "Process Temp [K]": inputs["Process temperature [K]"],
        "Speed [rpm]": inputs["Rotational speed [rpm]"],
        "Torque [Nm]": inputs["Torque [Nm]"],
        "Tool Wear [min]": inputs["Tool wear [min]"],
        "Predicted Class": prediction_result["predicted_label"],
        "Failure Probability": (
            f"{prediction_result['failure_probability'] * 100:.2f}%"
            if prediction_result["failure_probability"] is not None
            else "N/A"
        ),
        "Model": prediction_result["model_name"],
    }
    session_state["prediction_history"].insert(0, entry)
    return entry


def clear_prediction_history(session_state: Any) -> None:
    """Clear all saved predictions from the current session."""
    session_state["prediction_history"] = []


PAGE_RENDERERS = {
    "Dashboard": render_dashboard_page,
    "Machine Monitoring": render_monitoring_page,
    "AI Predictions": render_predictions_page,
    "Maintenance Alerts": render_alerts_page,
    "Maintenance History": render_history_page,
    "Reports and Analytics": render_reports_page,
    "Settings": render_settings_page,
}


def main() -> None:
    """Configure Streamlit and render the active industrial dashboard page."""
    st.set_page_config(
        page_title="AI-PredictOps | Predictive Maintenance System",
        page_icon="⚙️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_app_state(st.session_state)
    inject_custom_css(dark_mode=st.session_state.get("dark_mode", False))

    current_page = render_sidebar()
    render_navbar(current_page)

    renderer = PAGE_RENDERERS.get(current_page, render_dashboard_page)
    renderer()


if __name__ == "__main__":
    main()
