"""Maintenance History & Session Prediction Audit Logs page."""

from __future__ import annotations

from datetime import date
import pandas as pd
import streamlit as st

from src.services.fleet_service import add_maintenance_record
from src.ui.components import render_empty_state


@st.dialog("Add Maintenance Record")
def _open_add_maintenance_dialog() -> None:
    """Modal form to log a preventive or corrective maintenance record."""
    machines = st.session_state["machines"]
    machine_choices = [f"{m['machine_id']} | {m['name']}" for m in machines]

    with st.form("add_maintenance_form"):
        if machine_choices:
            chosen = st.selectbox("Machine", options=machine_choices)
            m_id, m_name = chosen.split(" | ", 1)
        else:
            m_id = st.text_input("Machine ID", placeholder="MCH-101")
            m_name = st.text_input("Machine Name", placeholder="CNC Milling Center")

        c1, c2 = st.columns(2)
        maint_date = c1.date_input("Maintenance Date", value=date(2026, 12, 6))
        maint_type = c2.selectbox(
            "Maintenance Type",
            options=["Preventive", "Corrective", "Predictive Inspection"],
        )
        c3, c4 = st.columns(2)
        technician = c3.text_input("Technician / Responsible Person", placeholder="e.g., A. Sharma")
        maint_status = c4.selectbox("Maintenance Status", options=["Completed", "Scheduled", "In Progress"])
        downtime = st.number_input("Downtime (hours)", min_value=0.0, max_value=500.0, value=1.5, step=0.5)
        issue_detected = st.text_input("Issue Detected", placeholder="Describe symptom or routine inspection goal")
        action_taken = st.text_area("Action Taken", placeholder="Describe repair, calibration, or part replacement")

        b1, b2 = st.columns(2)
        save_clicked = b1.form_submit_button("Save Changes", type="primary", use_container_width=True)
        cancel_clicked = b2.form_submit_button("Cancel", use_container_width=True)

    if cancel_clicked:
        st.rerun()

    if save_clicked:
        if not str(m_id).strip() or not issue_detected.strip() or not action_taken.strip():
            st.error("Machine, Issue Detected, and Action Taken are required.")
            return
        add_maintenance_record(
            st.session_state,
            {
                "machine_id": str(m_id).strip(),
                "machine_name": str(m_name).strip(),
                "maintenance_date": maint_date.strftime("%Y-%m-%d"),
                "maintenance_type": maint_type,
                "issue_detected": issue_detected.strip(),
                "action_taken": action_taken.strip(),
                "technician": technician.strip() or "Unassigned",
                "status": maint_status,
                "downtime_hours": float(downtime),
            },
        )
        st.session_state["history_flash"] = f"Added {maint_type} maintenance record for {m_id}."
        st.rerun()


@st.dialog("Confirm Clear Prediction History")
def _open_clear_predictions_dialog() -> None:
    """Confirm before clearing session AI prediction logs."""
    st.warning("Clear all AI prediction records from the current browser session?")
    c1, c2 = st.columns(2)
    if c1.button("Clear History", type="primary", use_container_width=True):
        st.session_state["prediction_history"] = []
        st.session_state["history_flash"] = "Session AI prediction history cleared."
        st.rerun()
    if c2.button("Cancel", use_container_width=True):
        st.rerun()


def render_history_page() -> None:
    """Render equipment maintenance logs and session AI prediction history."""
    if st.session_state.get("history_flash"):
        st.success(st.session_state.pop("history_flash"))

    tab_maint, tab_preds = st.tabs(["Equipment Maintenance Logs", "Session AI Prediction History"])

    with tab_maint:
        records = st.session_state["maintenance_history"]
        c1, c2, c3, c4, c5 = st.columns([2.0, 1.1, 1.1, 1.3, 1.2])
        search_q = c1.text_input("Search logs", placeholder="Machine, issue, technician...", key="hist_search")
        start_date = c2.date_input("From Date", value=date(2026, 9, 1), key="hist_start_date")
        end_date = c3.date_input("To Date", value=date(2026, 12, 31), key="hist_end_date")
        sort_opt = c4.selectbox(
            "Sort by",
            options=["Date (Newest First)", "Date (Oldest First)", "Machine ID"],
            key="hist_sort",
        )
        with c5:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("➕ Add Record", type="primary", use_container_width=True, key="hist_add_btn"):
                _open_add_maintenance_dialog()

        filtered = list(records)
        s_iso = start_date.strftime("%Y-%m-%d")
        e_iso = end_date.strftime("%Y-%m-%d")
        filtered = [r for r in filtered if s_iso <= r["maintenance_date"] <= e_iso]

        if search_q.strip():
            q = search_q.strip().lower()
            filtered = [
                r for r in filtered
                if q in r["machine_id"].lower()
                or q in r["machine_name"].lower()
                or q in r["issue_detected"].lower()
                or q in r["action_taken"].lower()
                or q in r["technician"].lower()
            ]

        if sort_opt == "Date (Newest First)":
            filtered.sort(key=lambda r: r["maintenance_date"], reverse=True)
        elif sort_opt == "Date (Oldest First)":
            filtered.sort(key=lambda r: r["maintenance_date"])
        else:
            filtered.sort(key=lambda r: r["machine_id"])

        if not filtered:
            render_empty_state("No Maintenance Records", "No maintenance logs match your filters.")
        else:
            df_hist = pd.DataFrame(
                [
                    {
                        "Record ID": r["record_id"],
                        "Machine ID & Name": f"{r['machine_id']} — {r['machine_name']}",
                        "Maintenance Date": r["maintenance_date"],
                        "Maintenance Type": r["maintenance_type"],
                        "Issue Detected": r["issue_detected"],
                        "Action Taken": r["action_taken"],
                        "Technician": r["technician"],
                        "Downtime (h)": r.get("downtime_hours", 0.0),
                        "Status": r["status"],
                    }
                    for r in filtered
                ]
            )
            st.dataframe(df_hist, use_container_width=True, hide_index=True)
            st.download_button(
                label="Export Maintenance Logs (CSV)",
                data=df_hist.to_csv(index=False).encode("utf-8"),
                file_name="maintenance_history.csv",
                mime="text/csv",
            )

    with tab_preds:
        preds = st.session_state["prediction_history"]
        col_l, col_r = st.columns([1.4, 4.6])
        if col_l.button(
            "Clear History",
            disabled=len(preds) == 0,
            key="clear_session_preds_btn",
            use_container_width=True,
        ):
            _open_clear_predictions_dialog()

        if not preds:
            render_empty_state("No Session Predictions", "Run predictions on the **AI Predictions** page to see them here.")
        else:
            pred_df = pd.DataFrame(preds)
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Session Prediction History (CSV)",
                data=pred_df.to_csv(index=False).encode("utf-8"),
                file_name="session_prediction_history.csv",
                mime="text/csv",
            )
