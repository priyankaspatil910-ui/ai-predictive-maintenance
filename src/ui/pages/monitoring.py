"""Machine Monitoring page with CRUD, filtering, sorting, and detail inspection."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_processing import VALID_PRODUCT_TYPES
from src.services.fleet_service import (
    add_machine_record,
    delete_machine_record,
    generate_machine_sensor_trend,
    update_machine_record,
)
from src.ui.components import render_empty_state, render_machine_card, status_badge_html


@st.dialog("Add New Machine")
def _open_add_machine_dialog() -> None:
    """Modal dialog to add a new machine to the monitored sample fleet."""
    with st.form("add_machine_form"):
        col1, col2 = st.columns(2)
        with col1:
            machine_id = st.text_input("Machine ID", placeholder="e.g., MCH-109")
            name = st.text_input("Machine Name", placeholder="e.g., Vertical Turret Mill V2")
            machine_type = st.text_input("Machine Category", value="CNC Milling")
            quality_type = st.selectbox("Quality Variant (AI4I Type)", options=list(VALID_PRODUCT_TYPES), index=1)
            air_temp = st.number_input("Air temperature [K]", min_value=200.0, max_value=450.0, value=300.0, step=0.1)
            process_temp = st.number_input("Process temperature [K]", min_value=200.0, max_value=500.0, value=310.0, step=0.1)
        with col2:
            speed = st.number_input("Rotational speed [rpm]", min_value=0.0, max_value=10000.0, value=1500.0, step=10.0)
            torque = st.number_input("Torque [Nm]", min_value=0.0, max_value=300.0, value=40.0, step=0.5)
            tool_wear = st.number_input("Tool wear [min]", min_value=0.0, max_value=1000.0, value=50.0, step=1.0)
            vibration = st.number_input("Vibration [mm/s] (Demo Telemetry)", min_value=0.1, max_value=50.0, value=2.2, step=0.1)
            pressure = st.number_input("Pressure [bar] (Demo Telemetry)", min_value=0.1, max_value=100.0, value=6.5, step=0.1)
            op_hours = st.number_input("Operating Hours", min_value=0, max_value=100000, value=500, step=10)

        last_maint = st.date_input("Last Maintenance Date", value=date(2026, 11, 20))
        btn_col1, btn_col2 = st.columns(2)
        save_clicked = btn_col1.form_submit_button("Save Changes", type="primary", use_container_width=True)
        cancel_clicked = btn_col2.form_submit_button("Cancel", use_container_width=True)

    if cancel_clicked:
        st.rerun()

    if save_clicked:
        if not machine_id.strip() or not name.strip():
            st.error("Machine ID and Machine Name are required.")
            return
        try:
            add_machine_record(
                st.session_state,
                {
                    "machine_id": machine_id.strip().upper(),
                    "name": name.strip(),
                    "machine_type": machine_type.strip() or "Industrial Machine",
                    "quality_type": quality_type,
                    "air_temp_k": float(air_temp),
                    "process_temp_k": float(process_temp),
                    "rotational_speed_rpm": float(speed),
                    "torque_nm": float(torque),
                    "tool_wear_min": float(tool_wear),
                    "vibration_mm_s": float(vibration),
                    "pressure_bar": float(pressure),
                    "operating_hours": int(op_hours),
                    "last_maintenance_date": last_maint.strftime("%Y-%m-%d"),
                    "next_maintenance_date": "2026-12-30",
                },
            )
            st.session_state["flash_message"] = f"Machine '{machine_id.strip().upper()}' added and scored by ML model."
            st.rerun()
        except Exception as exc:
            st.error(str(exc))


@st.dialog("Edit Machine Details")
def _open_edit_machine_dialog(machine: dict[str, Any]) -> None:
    """Modal dialog to edit machine parameters and re-score risk."""
    with st.form(f"edit_machine_form_{machine['machine_id']}"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Machine Name", value=machine["name"])
            machine_type = st.text_input("Machine Category", value=machine["machine_type"])
            quality_type = st.selectbox(
                "Quality Variant (AI4I Type)",
                options=list(VALID_PRODUCT_TYPES),
                index=list(VALID_PRODUCT_TYPES).index(machine["quality_type"]),
            )
            air_temp = st.number_input("Air temperature [K]", min_value=200.0, max_value=450.0, value=float(machine["air_temp_k"]), step=0.1)
            process_temp = st.number_input("Process temperature [K]", min_value=200.0, max_value=500.0, value=float(machine["process_temp_k"]), step=0.1)
        with col2:
            speed = st.number_input("Rotational speed [rpm]", min_value=0.0, max_value=10000.0, value=float(machine["rotational_speed_rpm"]), step=10.0)
            torque = st.number_input("Torque [Nm]", min_value=0.0, max_value=300.0, value=float(machine["torque_nm"]), step=0.5)
            tool_wear = st.number_input("Tool wear [min]", min_value=0.0, max_value=1000.0, value=float(machine["tool_wear_min"]), step=1.0)
            vibration = st.number_input("Vibration [mm/s] (Demo)", min_value=0.1, max_value=50.0, value=float(machine["vibration_mm_s"]), step=0.1)
            pressure = st.number_input("Pressure [bar] (Demo)", min_value=0.1, max_value=100.0, value=float(machine["pressure_bar"]), step=0.1)
            op_hours = st.number_input("Operating Hours", min_value=0, max_value=100000, value=int(machine["operating_hours"]), step=10)

        btn_col1, btn_col2 = st.columns(2)
        save_clicked = btn_col1.form_submit_button("Save Changes", type="primary", use_container_width=True)
        cancel_clicked = btn_col2.form_submit_button("Cancel", use_container_width=True)

    if cancel_clicked:
        st.rerun()

    if save_clicked:
        if not name.strip():
            st.error("Machine Name cannot be empty.")
            return
        update_machine_record(
            st.session_state,
            machine["machine_id"],
            {
                "name": name.strip(),
                "machine_type": machine_type.strip() or machine["machine_type"],
                "quality_type": quality_type,
                "air_temp_k": float(air_temp),
                "process_temp_k": float(process_temp),
                "rotational_speed_rpm": float(speed),
                "torque_nm": float(torque),
                "tool_wear_min": float(tool_wear),
                "vibration_mm_s": float(vibration),
                "pressure_bar": float(pressure),
                "operating_hours": int(op_hours),
            },
        )
        st.session_state["flash_message"] = f"Updated '{machine['machine_id']}' and recalculated failure risk."
        st.rerun()


@st.dialog("Confirm Machine Deletion")
def _open_delete_machine_dialog(machine: dict[str, Any]) -> None:
    """Require explicit user confirmation before deleting a machine."""
    st.warning(
        f"Are you sure you want to delete **{machine['name']}** (`{machine['machine_id']}`)? "
        "This removes the asset from the current demo session."
    )
    col1, col2 = st.columns(2)
    if col1.button("Delete Machine", type="primary", use_container_width=True):
        delete_machine_record(st.session_state, machine["machine_id"])
        st.session_state["flash_message"] = f"Deleted machine '{machine['machine_id']}'."
        st.rerun()
    if col2.button("Cancel", use_container_width=True):
        st.rerun()


def _render_machine_detail_view(machine: dict[str, Any]) -> None:
    """Render full inspection view for a single selected machine."""
    top_l, top_r = st.columns([1.2, 4.8])
    with top_l:
        if st.button("← Back", key="detail_back_btn", use_container_width=True):
            st.session_state["selected_machine_id"] = None
            st.rerun()
    with top_r:
        st.markdown(
            f"### {machine['name']} (`{machine['machine_id']}`) &nbsp; {status_badge_html(machine['status'])}",
            unsafe_allow_html=True,
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Health Score", f"{machine['health_score']} / 100")
    c2.metric("ML Failure Risk", f"{machine['failure_probability'] * 100:.2f}%")
    c3.metric("Risk Category", machine["risk_category"])
    c4.metric("Operating Hours", f"{machine['operating_hours']:,} hrs")

    st.caption(f"Risk Scoring Source: **{machine['prediction_source']}**")

    # Sensor readings grid
    st.markdown('<div class="panel-header">Current Operating & Telemetry Parameters</div>', unsafe_allow_html=True)
    s_df = pd.DataFrame(
        [
            {"Parameter": "Product Quality Type", "Value": machine["quality_type"], "Source": "AI4I Model Feature"},
            {"Parameter": "Air temperature [K]", "Value": f"{machine['air_temp_k']:.2f} K", "Source": "AI4I Model Feature"},
            {"Parameter": "Process temperature [K]", "Value": f"{machine['process_temp_k']:.2f} K", "Source": "AI4I Model Feature"},
            {"Parameter": "Rotational speed [rpm]", "Value": f"{machine['rotational_speed_rpm']:.1f} rpm", "Source": "AI4I Model Feature"},
            {"Parameter": "Torque [Nm]", "Value": f"{machine['torque_nm']:.2f} Nm", "Source": "AI4I Model Feature"},
            {"Parameter": "Tool wear [min]", "Value": f"{machine['tool_wear_min']:.1f} min", "Source": "AI4I Model Feature"},
            {"Parameter": "Vibration Level [mm/s]", "Value": f"{machine['vibration_mm_s']:.2f} mm/s", "Source": "Simulated Telemetry (Demo)"},
            {"Parameter": "Pressure [bar]", "Value": f"{machine['pressure_bar']:.2f} bar", "Source": "Simulated Telemetry (Demo)"},
        ]
    )
    st.dataframe(s_df, use_container_width=True, hide_index=True)

    # Historical trends (clearly marked simulated demo)
    st.markdown('<div class="panel-header">Historical Sensor Trends (Simulated 14-Day Demo Series)</div>', unsafe_allow_html=True)
    trend_df = generate_machine_sensor_trend(machine)
    trend_metric = st.selectbox(
        "Trend metric",
        options=["Process Temp [K]", "Vibration [mm/s]", "Torque [Nm]"],
        key="detail_trend_metric",
    )
    fig_trend = px.line(
        trend_df,
        x="Date",
        y=trend_metric,
        markers=True,
        title=f"14-Day Simulated {trend_metric} Trend — {machine['machine_id']}",
    )
    fig_trend.update_layout(height=290, margin=dict(t=40, b=20, l=10, r=10))
    st.plotly_chart(fig_trend, use_container_width=True)

    col_a, col_m = st.columns(2)
    with col_a:
        st.markdown('<div class="panel-header">Previous Alerts</div>', unsafe_allow_html=True)
        m_alerts = [a for a in st.session_state["alerts"] if a["machine_id"] == machine["machine_id"]]
        if m_alerts:
            st.dataframe(pd.DataFrame(m_alerts)[["alert_id", "severity", "status", "timestamp", "description"]], use_container_width=True, hide_index=True)
        else:
            render_empty_state("No Alerts", "No alerts recorded for this machine.")

    with col_m:
        st.markdown('<div class="panel-header">Maintenance Records</div>', unsafe_allow_html=True)
        m_hist = [h for h in st.session_state["maintenance_history"] if h["machine_id"] == machine["machine_id"]]
        if m_hist:
            st.dataframe(pd.DataFrame(m_hist)[["record_id", "maintenance_date", "maintenance_type", "status", "action_taken"]], use_container_width=True, hide_index=True)
        else:
            render_empty_state("No Records", "No maintenance history entries for this machine.")

    st.markdown('<div class="panel-header">AI Predictions</div>', unsafe_allow_html=True)
    m_preds = [
        p for p in st.session_state["prediction_history"]
        if machine["machine_id"] in str(p.get("Machine", ""))
    ]
    if m_preds:
        st.dataframe(pd.DataFrame(m_preds), use_container_width=True, hide_index=True)
    else:
        render_empty_state("No Machine-Specific Predictions", "Click below to run a live ML prediction for this machine.")

    if st.button("Run AI Failure Prediction for This Machine", type="primary", key="detail_run_pred"):
        st.session_state["predict_prefill_machine_id"] = machine["machine_id"]
        st.session_state["current_page"] = "AI Predictions"
        st.rerun()


def render_monitoring_page() -> None:
    """Render the Machine Monitoring page (fleet cards/table + detail view)."""
    if st.session_state.get("flash_message"):
        st.success(st.session_state.pop("flash_message"))

    machines = st.session_state["machines"]
    selected_id = st.session_state.get("selected_machine_id")
    if selected_id:
        match = next((m for m in machines if m["machine_id"] == selected_id), None)
        if match:
            _render_machine_detail_view(match)
            return
        st.session_state["selected_machine_id"] = None

    # Top controls row
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([2.2, 1.4, 1.6, 1.2, 1.3])
    with ctrl1:
        search_query = st.text_input(
            "Search machines",
            value=st.session_state.get("global_search", ""),
            placeholder="Search by Machine ID or Name...",
            key="monitoring_search",
        )
        st.session_state["global_search"] = search_query
    with ctrl2:
        status_filter = st.selectbox(
            "Filter by Status",
            options=["All", "Healthy", "Warning", "Critical"],
            key="monitoring_status_filter",
        )
    with ctrl3:
        sort_by = st.selectbox(
            "Sort by",
            options=["Failure Risk (High → Low)", "Health Score (Low → High)", "Health Score (High → Low)", "Operating Hours (High → Low)", "Machine ID (A → Z)"],
            key="monitoring_sort_by",
        )
    with ctrl4:
        view_mode = st.selectbox("View Mode", options=["Cards", "Table"], key="monitoring_view_mode")
    with ctrl5:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        if st.button("➕ Add Machine", type="primary", use_container_width=True, key="btn_add_machine"):
            _open_add_machine_dialog()

    # Apply search & filter
    filtered = list(machines)
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = [
            m for m in filtered
            if q in m["machine_id"].lower() or q in m["name"].lower() or q in m["machine_type"].lower()
        ]
    if status_filter != "All":
        filtered = [m for m in filtered if m["status"] == status_filter]

    # Sort
    if sort_by == "Failure Risk (High → Low)":
        filtered.sort(key=lambda m: m["failure_probability"], reverse=True)
    elif sort_by == "Health Score (Low → High)":
        filtered.sort(key=lambda m: m["health_score"])
    elif sort_by == "Health Score (High → Low)":
        filtered.sort(key=lambda m: m["health_score"], reverse=True)
    elif sort_by == "Operating Hours (High → Low)":
        filtered.sort(key=lambda m: m["operating_hours"], reverse=True)
    else:
        filtered.sort(key=lambda m: m["machine_id"])

    st.caption(f"Showing **{len(filtered)}** of **{len(machines)}** sample machines (Risk & Health scored by trained AI4I ML model).")

    if not filtered:
        render_empty_state("No Matching Machines", "Try clearing your search text or changing the status filter.")
        return

    if view_mode == "Table":
        table_df = pd.DataFrame(
            [
                {
                    "Machine ID": m["machine_id"],
                    "Machine Name": m["name"],
                    "Type": f"{m['machine_type']} ({m['quality_type']})",
                    "Status": m["status"],
                    "Process Temp [K]": m["process_temp_k"],
                    "Vibration [mm/s]*": m["vibration_mm_s"],
                    "Pressure [bar]*": m["pressure_bar"],
                    "Operating Hrs": m["operating_hours"],
                    "Health Score": m["health_score"],
                    "Last Maintenance": m["last_maintenance_date"],
                    "Failure Risk": f"{m['failure_probability'] * 100:.1f}% ({m['risk_category']})",
                }
                for m in filtered
            ]
        )
        st.dataframe(table_df, use_container_width=True, hide_index=True)
        st.caption("*Vibration and Pressure are simulated telemetry fields for demo display.")

        st.markdown("#### Quick Machine Actions")
        act_c1, act_c2, act_c3, act_c4 = st.columns([2.2, 1.2, 1.0, 1.0])
        chosen_id = act_c1.selectbox(
            "Select machine",
            options=[m["machine_id"] for m in filtered],
            format_func=lambda mid: f"{mid} — {next(x['name'] for x in filtered if x['machine_id'] == mid)}",
            key="table_action_select",
        )
        chosen_machine = next(m for m in filtered if m["machine_id"] == chosen_id)
        if act_c2.button("View Details", use_container_width=True, key="table_view_btn"):
            st.session_state["selected_machine_id"] = chosen_id
            st.rerun()
        if act_c3.button("✏️ Edit", use_container_width=True, key="table_edit_btn"):
            _open_edit_machine_dialog(chosen_machine)
        if act_c4.button("🗑️ Delete", use_container_width=True, key="table_del_btn"):
            _open_delete_machine_dialog(chosen_machine)
    else:
        for i in range(0, len(filtered), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(filtered):
                    machine = filtered[i + j]
                    with cols[j]:
                        render_machine_card(machine)
                        b1, b2, b3 = st.columns([1.4, 0.9, 0.9])
                        if b1.button("View Details", key=f"view_{machine['machine_id']}", use_container_width=True):
                            st.session_state["selected_machine_id"] = machine["machine_id"]
                            st.rerun()
                        if b2.button("✏️ Edit", key=f"edit_{machine['machine_id']}", use_container_width=True):
                            _open_edit_machine_dialog(machine)
                        if b3.button("🗑️ Delete", key=f"del_{machine['machine_id']}", use_container_width=True):
                            _open_delete_machine_dialog(machine)
