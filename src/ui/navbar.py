"""Consistent top navigation bar across all dashboard pages."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

PAGE_SUBTITLES: dict[str, str] = {
    "Dashboard": "Plant-wide health summary, risk distribution, and active maintenance overview",
    "Machine Monitoring": "Live sample fleet status, sensor inspection, and asset management",
    "AI Predictions": "Run real-time failure risk inference using the trained AI4I 2020 ML pipeline",
    "Maintenance Alerts": "Triage, acknowledge, and resolve equipment warnings and critical alerts",
    "Maintenance History": "Preventive & corrective work orders and session prediction audit logs",
    "Reports and Analytics": "Fleet health trends, downtime insights, and AI4I model evaluation",
    "Settings": "Appearance preferences, model diagnostics, and prototype data controls",
}


def render_navbar(current_page: str) -> None:
    """Render top navigation bar with title, global search, alert bell, profile, and date/time."""
    alerts = st.session_state.get("alerts", [])
    open_alerts = [a for a in alerts if a["status"] != "Resolved"]
    critical_open = [a for a in open_alerts if a["severity"] == "Critical"]

    col_title, col_search, col_bell, col_profile = st.columns([3.4, 2.2, 1.1, 1.5])

    with col_title:
        now_str = datetime.now().strftime("%d %b %Y • %I:%M %p")
        subtitle = PAGE_SUBTITLES.get(current_page, "AI-Based Predictive Maintenance System")
        st.markdown(
            f"""
            <div>
                <div class="navbar-title">{current_page}</div>
                <div class="navbar-subtitle">{subtitle} &nbsp;|&nbsp; {now_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_search:
        search_val = st.text_input(
            "Global Search",
            value=st.session_state.get("global_search", ""),
            placeholder="Search machine ID or name...",
            label_visibility="collapsed",
            key="navbar_global_search",
        )
        if search_val != st.session_state.get("global_search", ""):
            st.session_state["global_search"] = search_val
            if search_val.strip() and current_page != "Machine Monitoring":
                st.session_state["current_page"] = "Machine Monitoring"
                st.rerun()

    with col_bell:
        bell_label = f"🔔 {len(open_alerts)}"
        if st.button(
            bell_label,
            key="navbar_alerts_btn",
            help=f"{len(open_alerts)} open alerts ({len(critical_open)} critical). Click to open Alerts.",
            use_container_width=True,
        ):
            st.session_state["current_page"] = "Maintenance Alerts"
            st.rerun()

    with col_profile:
        with st.popover("👤 Demo Engineer", use_container_width=True):
            st.markdown("**Reliability Engineer**")
            st.caption("CSE Mini-Project Demo Session")
            dark_mode = st.toggle(
                "Dark Mode",
                value=st.session_state.get("dark_mode", False),
                key="navbar_dark_toggle",
            )
            if dark_mode != st.session_state.get("dark_mode", False):
                st.session_state["dark_mode"] = dark_mode
                st.rerun()
            if st.button("Open Settings", key="navbar_open_settings", use_container_width=True):
                st.session_state["current_page"] = "Settings"
                st.rerun()

    st.markdown("<hr style='margin: 0.45rem 0 1rem 0; border-color: rgba(148,163,184,0.25);'>", unsafe_allow_html=True)
