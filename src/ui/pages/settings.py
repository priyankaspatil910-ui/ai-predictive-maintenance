"""Application Settings, Theme Preferences, and ML Pipeline Diagnostics."""

from __future__ import annotations

import streamlit as st

from src.services.fleet_service import get_cached_ml_artifacts, init_app_state


@st.dialog("Confirm Demo Data Reset")
def _open_reset_demo_dialog() -> None:
    """Confirm before resetting session machines, alerts, and history to defaults."""
    st.warning("Reset all sample machines, maintenance alerts, maintenance logs, and prediction history to initial defaults?")
    c1, c2 = st.columns(2)
    if c1.button("Confirm Reset", type="primary", use_container_width=True):
        init_app_state(st.session_state, force_reset=True)
        st.session_state["settings_flash"] = "Sample fleet, alerts, and history reset to initial state."
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


def render_settings_page() -> None:
    """Render application preferences, model status, and prototype disclaimers."""
    if st.session_state.get("settings_flash"):
        st.success(st.session_state.pop("settings_flash"))

    st.markdown('<div class="panel-header">Appearance & Display Preferences</div>', unsafe_allow_html=True)
    dark_mode = st.toggle(
        "Enable Dark Mode (Default is Light Mode: Navy, White & Light Grey)",
        value=st.session_state.get("dark_mode", False),
        key="settings_dark_mode_toggle",
    )
    if dark_mode != st.session_state.get("dark_mode", False):
        st.session_state["dark_mode"] = dark_mode
        st.rerun()

    st.markdown('<div class="panel-header">Machine Learning Pipeline Status</div>', unsafe_allow_html=True)
    model, metadata = get_cached_ml_artifacts()
    if model is not None and metadata is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Selected Model", metadata["selected_model_name"])
        c2.metric("Training / Test Split", f"{metadata['train_samples']:,} / {metadata['test_samples']:,}")
        c3.metric("Serialization Verified", str(metadata.get("serialization_verified", True)))
        st.write(f"**Trained Feature Order:** `{metadata['feature_columns']}`")
    else:
        st.warning("Model artifacts not loaded. Run `python -m src.train_model` in terminal to train and serialize the pipeline.")

    st.markdown('<div class="panel-header">Session & Demo Data Controls</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    if b1.button("🔄 Refresh Dashboard Data", use_container_width=True, key="settings_refresh_btn"):
        st.session_state["settings_flash"] = "Dashboard refreshed."
        st.rerun()
    if b2.button("Reset Sample Fleet & Alerts", type="primary", use_container_width=True, key="settings_reset_btn"):
        _open_reset_demo_dialog()

    st.markdown('<div class="panel-header">Academic Prototype & Honest Data Disclosure</div>', unsafe_allow_html=True)
    st.info(
        "- **Project Title:** AI-Based Predictive Maintenance System for Industries (CSE Mini-Project)\n"
        "- **ML Dataset:** AI4I 2020 Predictive Maintenance Dataset (Synthetic UCI Benchmark, 10,000 rows)\n"
        "- **Fleet Telemetry & Alerts:** Sample demonstration fleet scored by the trained Scikit-learn pipeline; "
        "not connected to physical factory PLCs or real-time IoT hardware.\n"
        "- **Prediction Scope:** Statistical failure-risk classification estimates only—never guaranteed real-world safety diagnostics."
    )
