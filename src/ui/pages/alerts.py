"""Maintenance Alerts page with filtering, detail view, and confirmation dialogs."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.services.fleet_service import update_alert_status
from src.ui.components import render_empty_state, status_badge_html


@st.dialog("Alert Details")
def _open_alert_details_dialog(alert: dict[str, Any]) -> None:
    """Show complete details for a selected maintenance alert."""
    st.markdown(
        f"**{alert['alert_id']} — {alert['machine_name']}** (`{alert['machine_id']}`)"
    )
    st.markdown(
        f"Severity: {status_badge_html(alert['severity'])} &nbsp; Status: {status_badge_html(alert['status'])}",
        unsafe_allow_html=True,
    )
    st.write(f"**Timestamp:** {alert['timestamp']}")
    st.write(f"**Description:** {alert['description']}")
    st.info(f"**Recommended Action:** {alert['recommended_action']}")
    if st.button("Close", use_container_width=True):
        st.rerun()


@st.dialog("Confirm Alert Status Update")
def _open_alert_confirm_dialog(alert: dict[str, Any], target_status: str) -> None:
    """Require explicit user confirmation before acknowledging or resolving an alert."""
    st.warning(
        f"Confirm changing alert **{alert['alert_id']}** (`{alert['machine_name']}`) "
        f"from **{alert['status']}** to **{target_status}**?"
    )
    st.caption(f"Description: {alert['description']}")
    c1, c2 = st.columns(2)
    if c1.button(f"Confirm {target_status}", type="primary", use_container_width=True):
        update_alert_status(st.session_state, alert["alert_id"], target_status)
        st.session_state["alert_flash"] = f"Alert '{alert['alert_id']}' marked as {target_status}."
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


def render_alerts_page() -> None:
    """Render the Maintenance Alerts management interface."""
    if st.session_state.get("alert_flash"):
        st.success(st.session_state.pop("alert_flash"))

    alerts = st.session_state["alerts"]

    # Summary strip
    active_cnt = sum(1 for a in alerts if a["status"] == "Active")
    ack_cnt = sum(1 for a in alerts if a["status"] == "Acknowledged")
    res_cnt = sum(1 for a in alerts if a["status"] == "Resolved")
    crit_cnt = sum(1 for a in alerts if a["severity"] == "Critical" and a["status"] != "Resolved")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Critical Open Alerts", crit_cnt)
    m2.metric("Active (Unacknowledged)", active_cnt)
    m3.metric("Acknowledged", ack_cnt)
    m4.metric("Resolved", res_cnt)

    # Search & filters
    f1, f2, f3 = st.columns([2.4, 1.3, 1.3])
    search_text = f1.text_input(
        "Search alerts",
        placeholder="Search by Alert ID, Machine, or Description...",
        key="alerts_search_input",
    )
    sev_filter = f2.selectbox(
        "Filter by Severity",
        options=["All", "Critical", "Warning", "Info"],
        key="alerts_severity_filter",
    )
    status_filter = f3.selectbox(
        "Filter by Status",
        options=["All", "Active", "Acknowledged", "Resolved"],
        key="alerts_status_filter",
    )

    filtered = list(alerts)
    if search_text.strip():
        q = search_text.strip().lower()
        filtered = [
            a for a in filtered
            if q in a["alert_id"].lower()
            or q in a["machine_name"].lower()
            or q in a["description"].lower()
        ]
    if sev_filter != "All":
        filtered = [a for a in filtered if a["severity"] == sev_filter]
    if status_filter != "All":
        filtered = [a for a in filtered if a["status"] == status_filter]

    if not filtered:
        render_empty_state("No Alerts Found", "No alerts match the current search and filter criteria.")
        return

    table_df = pd.DataFrame(
        [
            {
                "Alert ID": a["alert_id"],
                "Machine": a["machine_name"],
                "Description": a["description"],
                "Severity": a["severity"],
                "Date & Time": a["timestamp"],
                "Recommended Action": a["recommended_action"],
                "Status": a["status"],
            }
            for a in filtered
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="panel-header">Alert Triage & Actions</div>', unsafe_allow_html=True)
    for alert in filtered:
        with st.container(border=True):
            top_l, top_r = st.columns([3.5, 2.5])
            with top_l:
                st.markdown(
                    f"**{alert['alert_id']}** &bull; **{alert['machine_name']}** "
                    f"&nbsp; {status_badge_html(alert['severity'])} &nbsp; {status_badge_html(alert['status'])}",
                    unsafe_allow_html=True,
                )
                st.write(alert["description"])
                st.caption(f"Timestamp: {alert['timestamp']} | Recommended: {alert['recommended_action']}")
            with top_r:
                b1, b2, b3 = st.columns(3)
                if b1.button("View Details", key=f"alert_view_{alert['alert_id']}", use_container_width=True):
                    _open_alert_details_dialog(alert)
                if b2.button(
                    "Acknowledge",
                    key=f"alert_ack_{alert['alert_id']}",
                    disabled=alert["status"] in ("Acknowledged", "Resolved"),
                    use_container_width=True,
                ):
                    _open_alert_confirm_dialog(alert, "Acknowledged")
                if b3.button(
                    "Resolve",
                    key=f"alert_res_{alert['alert_id']}",
                    type="primary" if alert["status"] != "Resolved" else "secondary",
                    disabled=alert["status"] == "Resolved",
                    use_container_width=True,
                ):
                    _open_alert_confirm_dialog(alert, "Resolved")
