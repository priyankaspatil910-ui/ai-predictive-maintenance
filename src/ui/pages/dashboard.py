"""Main Dashboard overview page."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.services.fleet_service import compute_dashboard_kpis
from src.ui.components import render_empty_state, render_kpi_card


def render_dashboard_page() -> None:
    """Render the executive industrial overview dashboard."""
    machines = st.session_state["machines"]
    alerts = st.session_state["alerts"]
    predictions = st.session_state["prediction_history"]
    kpis = compute_dashboard_kpis(machines, alerts)

    st.info(
        "**Prototype Data Notice:** Fleet machine profiles, vibration/pressure values, and alert logs "
        "shown here are **sample demonstration data** (not connected to live factory PLC/IoT sensors). "
        "Failure probabilities and health scores are computed by the trained AI4I 2020 ML pipeline."
    )

    # 5 Summary KPI Cards
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Total Machines", kpis["total_machines"], "Monitored sample assets", accent="navy")
    with c2:
        render_kpi_card("Healthy Machines", kpis["healthy_machines"], "Normal operating range", accent="green")
    with c3:
        render_kpi_card("Machines at Risk", kpis["machines_at_risk"], "Warning or critical risk", accent="orange")
    with c4:
        render_kpi_card("Critical Alerts", kpis["critical_alerts"], "Open critical notifications", accent="red")
    with c5:
        render_kpi_card("Upcoming Maintenance", kpis["upcoming_maintenance"], "Inspection recommended", accent="teal")

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # Row 1: Machine Health Overview + Failure Risk Distribution
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown('<div class="panel-header">Machine Health Overview</div>', unsafe_allow_html=True)
        if machines:
            status_counts = (
                pd.DataFrame(machines)["status"]
                .value_counts()
                .reindex(["Healthy", "Warning", "Critical"], fill_value=0)
                .reset_index()
            )
            status_counts.columns = ["Status", "Count"]
            fig_health = px.pie(
                status_counts,
                names="Status",
                values="Count",
                hole=0.58,
                color="Status",
                color_discrete_map={
                    "Healthy": "#16A34A",
                    "Warning": "#D97706",
                    "Critical": "#DC2626",
                },
            )
            fig_health.update_traces(textinfo="label+value")
            fig_health.update_layout(
                margin=dict(t=15, b=15, l=10, r=10),
                height=310,
                legend_title_text="Condition",
            )
            st.plotly_chart(fig_health, use_container_width=True)
        else:
            render_empty_state("No Machines", "Add machines in Machine Monitoring to view health overview.")

    with col_right:
        st.markdown('<div class="panel-header">Failure Risk Distribution</div>', unsafe_allow_html=True)
        if machines:
            risk_order = ["Low", "Medium", "High", "Critical"]
            risk_counts = (
                pd.DataFrame(machines)["risk_category"]
                .value_counts()
                .reindex(risk_order, fill_value=0)
                .reset_index()
            )
            risk_counts.columns = ["Risk Category", "Machines"]
            fig_risk = px.bar(
                risk_counts,
                x="Risk Category",
                y="Machines",
                color="Risk Category",
                text="Machines",
                color_discrete_map={
                    "Low": "#16A34A",
                    "Medium": "#D97706",
                    "High": "#EA580C",
                    "Critical": "#DC2626",
                },
            )
            fig_risk.update_traces(textposition="outside")
            fig_risk.update_layout(
                showlegend=False,
                margin=dict(t=15, b=15, l=10, r=10),
                height=310,
                yaxis_range=[0, max(int(risk_counts["Machines"].max()) + 2, 4)],
            )
            st.plotly_chart(fig_risk, use_container_width=True)
        else:
            render_empty_state("No Risk Data", "No machine risk scores available.")

    # Row 2: Sensor Monitoring Snapshot
    st.markdown('<div class="panel-header">Sensor Monitoring Across Fleet (Sample Telemetry)</div>', unsafe_allow_html=True)
    if machines:
        sensor_choice = st.selectbox(
            "Select telemetry metric to compare",
            options=[
                "Process Temp [K]",
                "Vibration [mm/s] (Demo)",
                "Pressure [bar] (Demo)",
                "Operating Hours",
            ],
            key="dashboard_sensor_select",
        )
        field_map = {
            "Process Temp [K]": "process_temp_k",
            "Vibration [mm/s] (Demo)": "vibration_mm_s",
            "Pressure [bar] (Demo)": "pressure_bar",
            "Operating Hours": "operating_hours",
        }
        sensor_df = pd.DataFrame(
            [
                {
                    "Machine": f"{m['machine_id']} ({m['name'][:18]})",
                    "Value": m[field_map[sensor_choice]],
                    "Status": m["status"],
                }
                for m in machines
            ]
        )
        fig_sensor = px.bar(
            sensor_df,
            x="Machine",
            y="Value",
            color="Status",
            color_discrete_map={
                "Healthy": "#16A34A",
                "Warning": "#D97706",
                "Critical": "#DC2626",
            },
            labels={"Value": sensor_choice, "Machine": "Industrial Machine"},
        )
        fig_sensor.update_layout(height=300, margin=dict(t=15, b=20, l=10, r=10))
        st.plotly_chart(fig_sensor, use_container_width=True)

    # Row 3: Recent Alerts & Upcoming Maintenance
    col_alerts, col_maint = st.columns(2)
    with col_alerts:
        st.markdown('<div class="panel-header">Recent Alerts</div>', unsafe_allow_html=True)
        recent_alerts = [a for a in alerts if a["status"] != "Resolved"][:4]
        if recent_alerts:
            alert_df = pd.DataFrame(
                [
                    {
                        "Machine": a["machine_name"],
                        "Alert": a["description"][:52] + ("..." if len(a["description"]) > 52 else ""),
                        "Severity": a["severity"],
                        "Timestamp": a["timestamp"],
                    }
                    for a in recent_alerts
                ]
            )
            st.dataframe(alert_df, use_container_width=True, hide_index=True)
        else:
            render_empty_state("All Clear", "No active or unacknowledged alerts.")
        if st.button("Open Maintenance Alerts", key="dash_goto_alerts"):
            st.session_state["current_page"] = "Maintenance Alerts"
            st.rerun()

    with col_maint:
        st.markdown('<div class="panel-header">Upcoming Maintenance</div>', unsafe_allow_html=True)
        due_machines = sorted(
            [m for m in machines if m["status"] in ("Warning", "Critical")],
            key=lambda x: x["failure_probability"],
            reverse=True,
        )
        if due_machines:
            maint_df = pd.DataFrame(
                [
                    {
                        "Machine ID": m["machine_id"],
                        "Machine Name": m["name"],
                        "Status": m["status"],
                        "Failure Risk": f"{m['failure_probability'] * 100:.1f}%",
                        "Target Date": m["next_maintenance_date"],
                    }
                    for m in due_machines
                ]
            )
            st.dataframe(maint_df, use_container_width=True, hide_index=True)
        else:
            render_empty_state("No Urgent Maintenance", "All machines are currently in Healthy status.")
        if st.button("Inspect Machines", key="dash_goto_monitoring"):
            st.session_state["current_page"] = "Machine Monitoring"
            st.rerun()

    # Row 4: Recent AI Predictions
    st.markdown('<div class="panel-header">Recent AI Predictions</div>', unsafe_allow_html=True)
    if predictions:
        pred_df = pd.DataFrame(predictions[:5])
        cols_to_show = [
            c
            for c in [
                "Timestamp",
                "Machine",
                "Predicted Class",
                "Failure Probability",
                "Risk Category",
                "Recommended Action",
            ]
            if c in pred_df.columns
        ]
        st.dataframe(pred_df[cols_to_show], use_container_width=True, hide_index=True)
    else:
        render_empty_state("No Predictions Yet", "Run an AI failure prediction to view results here.")

    if st.button("Run AI Failure Prediction", type="primary", key="dash_goto_predict"):
        st.session_state["current_page"] = "AI Predictions"
        st.rerun()
