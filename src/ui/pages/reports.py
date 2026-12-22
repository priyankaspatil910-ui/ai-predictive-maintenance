"""Reports & Analytics page plus AI4I 2020 Dataset & Model Evaluation."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_processing import NUMERIC_FEATURES, PROCESSED_DATA_PATH
from src.train_model import EVAL_RESULTS_PATH
from src.ui.components import render_empty_state
from src.visualizations import (
    plot_class_distribution,
    plot_confusion_matrix_plotly,
    plot_failure_modes,
    plot_feature_distribution,
    plot_feature_importance_plotly,
    plot_feature_relationship,
    plot_model_comparison,
    plot_product_type_distribution,
    plot_roc_curves,
)


def _load_cleaned_dataset() -> pd.DataFrame | None:
    if not PROCESSED_DATA_PATH.exists():
        return None
    return pd.read_csv(PROCESSED_DATA_PATH)


def _load_eval_results() -> dict[str, Any] | None:
    if not EVAL_RESULTS_PATH.exists():
        return None
    return json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))


def render_reports_page() -> None:
    """Render Fleet Analytics, CSV Report Export, and AI4I ML Evaluation."""
    tab_fleet, tab_ml, tab_data = st.tabs(
        ["Fleet Operations Analytics", "AI4I Model Evaluation", "AI4I Dataset Explorer"]
    )

    with tab_fleet:
        machines = st.session_state["machines"]
        alerts = st.session_state["alerts"]
        history = st.session_state["maintenance_history"]

        st.info(
            "**Data Scope:** Fleet downtime, maintenance frequency, and alert severity analytics below "
            "reflect your live session fleet, alerts, and maintenance history logs (initialized with sample demo data)."
        )

        # Date range filter & Generate / Export Report controls
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.3, 1.3])
        rep_start = c1.date_input("Report Start Date", value=date(2026, 9, 1), key="rep_start")
        rep_end = c2.date_input("Report End Date", value=date(2026, 12, 31), key="rep_end")
        with c3:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            gen_clicked = st.button("Generate Report", type="primary", use_container_width=True, key="rep_gen_btn")
        with c4:
            st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
            apply_clicked = st.button("Apply Filters", use_container_width=True, key="rep_apply_btn")

        s_iso = rep_start.strftime("%Y-%m-%d")
        e_iso = rep_end.strftime("%Y-%m-%d")
        filtered_hist = [h for h in history if s_iso <= h["maintenance_date"] <= e_iso]

        if gen_clicked or apply_clicked:
            st.success(f"Report updated for period **{s_iso}** to **{e_iso}** ({len(filtered_hist)} maintenance records).")

        # Row 1: Machine Health Trends & Failure-Risk Snapshot
        col_a, col_b = st.columns(2)
        with col_a:
            if machines:
                health_df = pd.DataFrame(
                    [
                        {
                            "Machine": m["machine_id"],
                            "Health Score": m["health_score"],
                            "Status": m["status"],
                        }
                        for m in sorted(machines, key=lambda x: x["health_score"])
                    ]
                )
                fig_h = px.bar(
                    health_df,
                    x="Machine",
                    y="Health Score",
                    color="Status",
                    color_discrete_map={"Healthy": "#16A34A", "Warning": "#D97706", "Critical": "#DC2626"},
                    title="Machine Health Score Comparison Across Fleet",
                )
                fig_h.update_layout(height=320, yaxis_range=[0, 108])
                st.plotly_chart(fig_h, use_container_width=True)
            else:
                render_empty_state("No Machines", "No machines available for health trend chart.")

        with col_b:
            if machines:
                risk_df = pd.DataFrame(
                    [
                        {
                            "Machine": m["machine_id"],
                            "Failure Risk (%)": round(m["failure_probability"] * 100.0, 2),
                            "Risk Category": m["risk_category"],
                        }
                        for m in sorted(machines, key=lambda x: x["failure_probability"], reverse=True)
                    ]
                )
                fig_r = px.line(
                    risk_df,
                    x="Machine",
                    y="Failure Risk (%)",
                    markers=True,
                    title="ML-Estimated Failure Risk Profile Across Fleet",
                )
                fig_r.update_layout(height=320, yaxis_range=[0, 105])
                st.plotly_chart(fig_r, use_container_width=True)

        # Row 2: Downtime by Machine & Maintenance Frequency
        col_c, col_d = st.columns(2)
        with col_c:
            if filtered_hist:
                dt_df = (
                    pd.DataFrame(filtered_hist)
                    .groupby("machine_id", as_index=False)["downtime_hours"]
                    .sum()
                    .rename(columns={"machine_id": "Machine ID", "downtime_hours": "Total Downtime (hrs)"})
                )
                fig_dt = px.bar(
                    dt_df,
                    x="Machine ID",
                    y="Total Downtime (hrs)",
                    text_auto=".1f",
                    title="Logged Machine Downtime Statistics (Hours)",
                    color_discrete_sequence=["#0D9488"],
                )
                fig_dt.update_layout(height=320)
                st.plotly_chart(fig_dt, use_container_width=True)
            else:
                render_empty_state("No Downtime Logs", "No maintenance records found in the selected date range.")

        with col_d:
            if filtered_hist:
                freq_df = pd.DataFrame(filtered_hist).copy()
                freq_df["Month"] = freq_df["maintenance_date"].str.slice(0, 7)
                monthly = freq_df.groupby(["Month", "maintenance_type"]).size().reset_index(name="Count")
                fig_freq = px.bar(
                    monthly,
                    x="Month",
                    y="Count",
                    color="maintenance_type",
                    barmode="stack",
                    title="Maintenance Frequency by Month & Type",
                    labels={"maintenance_type": "Type", "Count": "Work Orders"},
                )
                fig_freq.update_layout(height=320)
                st.plotly_chart(fig_freq, use_container_width=True)
            else:
                render_empty_state("No Frequency Data", "Adjust the date range to view maintenance frequency.")

        # Row 3: Alerts by Severity & Preventive vs Corrective Summary
        col_e, col_f = st.columns(2)
        with col_e:
            sev_counts = (
                pd.DataFrame(alerts)["severity"]
                .value_counts()
                .reindex(["Critical", "Warning", "Info"], fill_value=0)
                .reset_index()
            )
            sev_counts.columns = ["Severity", "Count"]
            fig_sev = px.bar(
                sev_counts,
                x="Severity",
                y="Count",
                color="Severity",
                text="Count",
                color_discrete_map={"Critical": "#DC2626", "Warning": "#D97706", "Info": "#0D9488"},
                title="Number of Alerts by Severity",
            )
            fig_sev.update_layout(height=310, showlegend=False)
            st.plotly_chart(fig_sev, use_container_width=True)

        with col_f:
            if filtered_hist:
                pm_cm = (
                    pd.DataFrame(filtered_hist)["maintenance_type"]
                    .value_counts()
                    .reset_index()
                )
                pm_cm.columns = ["Maintenance Type", "Count"]
                fig_pm = px.pie(
                    pm_cm,
                    names="Maintenance Type",
                    values="Count",
                    hole=0.5,
                    title="Preventive vs. Corrective Maintenance Summary",
                    color_discrete_sequence=["#0D9488", "#DC2626", "#2563EB"],
                )
                fig_pm.update_layout(height=310)
                st.plotly_chart(fig_pm, use_container_width=True)
            else:
                render_empty_state("No Summary Data", "No maintenance logs in selected range.")

        # Export CSV Report
        st.markdown('<div class="panel-header">Export Fleet Summary Report</div>', unsafe_allow_html=True)
        export_df = pd.DataFrame(
            [
                {
                    "Machine ID": m["machine_id"],
                    "Machine Name": m["name"],
                    "Category": m["machine_type"],
                    "Status": m["status"],
                    "Health Score": m["health_score"],
                    "ML Failure Risk (%)": round(m["failure_probability"] * 100.0, 2),
                    "Risk Category": m["risk_category"],
                    "Operating Hours": m["operating_hours"],
                    "Last Maintenance": m["last_maintenance_date"],
                    "Scoring Source": m["prediction_source"],
                }
                for m in machines
            ]
        )
        st.dataframe(export_df, use_container_width=True, hide_index=True)
        st.download_button(
            label="Export Report (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"predictive_maintenance_report_{s_iso}_to_{e_iso}.csv",
            mime="text/csv",
            type="primary",
        )

    with tab_ml:
        eval_results = _load_eval_results()
        if not eval_results:
            st.error("Evaluation file `outputs/evaluation_results.json` not found. Run `python -m src.train_model` first.")
        else:
            st.write(
                f"Metrics evaluated on **held-out 20% stratified test set** (`{eval_results['test_samples']:,}` records, "
                f"`{eval_results['test_class_counts']['failure_1']}` failures). "
                f"Selected model: **`{eval_results['selected_model_name']}`**."
            )
            comp_rows = [
                {
                    "Model": name,
                    "Accuracy": m["accuracy"],
                    "Precision (Failure=1)": m["precision_failure"],
                    "Recall (Failure=1)": m["recall_failure"],
                    "F1-Score (Failure=1)": m["f1_failure"],
                    "ROC-AUC": m["roc_auc"],
                }
                for name, m in eval_results["models"].items()
            ]
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
            st.plotly_chart(plot_model_comparison(eval_results["models"]), use_container_width=True)

            c_cm, c_roc = st.columns(2)
            with c_cm:
                best_name = eval_results["selected_model_name"]
                st.plotly_chart(
                    plot_confusion_matrix_plotly(eval_results["models"][best_name]["confusion_matrix"], best_name),
                    use_container_width=True,
                )
            with c_roc:
                st.plotly_chart(plot_roc_curves(eval_results["models"]), use_container_width=True)

            fi = eval_results.get("feature_importance", {})
            if fi.get("supported"):
                st.plotly_chart(plot_feature_importance_plotly(fi, eval_results["selected_model_name"]), use_container_width=True)

    with tab_data:
        df = _load_cleaned_dataset()
        if df is None:
            st.error("Cleaned dataset `data/processed/ai4i2020_cleaned.csv` not found. Run `python -m src.data_processing`.")
        else:
            st.info("AI4I 2020 is a **synthetic** benchmark dataset (`10,000` records, `14` columns) used to train the ML pipeline.")
            st.dataframe(df.head(15), use_container_width=True)
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(plot_class_distribution(df), use_container_width=True)
            with col2:
                st.plotly_chart(plot_failure_modes(df), use_container_width=True)
            st.plotly_chart(plot_product_type_distribution(df), use_container_width=True)

            feat = st.selectbox("Inspect parameter distribution", options=NUMERIC_FEATURES, key="rep_feat_dist")
            st.plotly_chart(plot_feature_distribution(df, feat), use_container_width=True)

            r1, r2 = st.columns(2)
            x_f = r1.selectbox("X-axis feature", options=NUMERIC_FEATURES, index=2, key="rep_x")
            y_f = r2.selectbox("Y-axis feature", options=NUMERIC_FEATURES, index=3, key="rep_y")
            if x_f != y_f:
                st.plotly_chart(plot_feature_relationship(df, x_f, y_f), use_container_width=True)
