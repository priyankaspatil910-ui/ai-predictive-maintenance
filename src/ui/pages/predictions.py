"""AI Failure Prediction page connected to the trained AI4I 2020 ML pipeline."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_processing import FEATURE_COLUMNS, FEATURE_METADATA, VALID_PRODUCT_TYPES
from src.predict import get_maintenance_guidance, predict_machine_failure
from src.services.fleet_service import (
    get_cached_ml_artifacts,
    risk_category_from_probability,
)
from src.train_model import EVAL_RESULTS_PATH
from src.ui.components import render_empty_state, status_badge_html


def _build_risk_gauge(probability_pct: float) -> go.Figure:
    """Create a color-coded Plotly gauge chart for failure probability."""
    if probability_pct >= 75:
        bar_color = "#DC2626"
    elif probability_pct >= 50:
        bar_color = "#EA580C"
    elif probability_pct >= 25:
        bar_color = "#D97706"
    else:
        bar_color = "#16A34A"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_pct,
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": "Model-Estimated Failure Probability", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.32},
                "steps": [
                    {"range": [0, 25], "color": "rgba(22, 163, 74, 0.16)"},
                    {"range": [25, 50], "color": "rgba(217, 119, 6, 0.18)"},
                    {"range": [50, 75], "color": "rgba(234, 88, 12, 0.20)"},
                    {"range": [75, 100], "color": "rgba(220, 38, 38, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(t=45, b=10, l=25, r=25))
    return fig


def _suggested_priority(risk_category: str) -> str:
    """Map risk category to an operational inspection priority label."""
    return {
        "Critical": "Immediate (Priority 1 — Inspect before next heavy cycle)",
        "High": "Urgent (Priority 2 — Schedule inspection within current shift)",
        "Medium": "Planned (Priority 3 — Inspect during next scheduled downtime)",
        "Low": "Routine (Priority 4 — Continue standard preventive schedule)",
    }.get(risk_category, "Routine")


def _load_eval_feature_importance() -> list[dict[str, Any]]:
    """Read global feature importance from saved evaluation results if available."""
    if not EVAL_RESULTS_PATH.exists():
        return []
    data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    return data.get("feature_importance", {}).get("items", [])


def render_predictions_page() -> None:
    """Render the AI Failure Prediction interface."""
    model, metadata = get_cached_ml_artifacts()
    is_live_model = model is not None and metadata is not None

    if is_live_model:
        st.success(
            f"**Live ML Model Connected:** `{metadata['selected_model_name']}` "
            f"(trained on AI4I 2020 dataset, features: `{', '.join(FEATURE_COLUMNS)}`)."
        )
    else:
        st.warning(
            "**Demonstration Mode Active:** Trained model files (`models/best_model.joblib`) were not found. "
            "Run `python -m src.train_model` to enable live Scikit-learn predictions."
        )

    machines = st.session_state.get("machines", [])
    machine_options = ["Custom Manual Entry"] + [
        f"{m['machine_id']} — {m['name']}" for m in machines
    ]

    # Handle pre-selection when user clicks from Machine Detail view
    default_idx = 0
    prefill_id = st.session_state.pop("predict_prefill_machine_id", None)
    if prefill_id:
        for idx, opt in enumerate(machine_options):
            if opt.startswith(prefill_id):
                default_idx = idx
                break

    selected_opt = st.selectbox(
        "Select Machine (or choose Custom Manual Entry)",
        options=machine_options,
        index=default_idx,
        key="pred_machine_selector",
    )

    selected_machine = None
    if selected_opt != "Custom Manual Entry":
        chosen_id = selected_opt.split(" — ", 1)[0]
        selected_machine = next((m for m in machines if m["machine_id"] == chosen_id), None)

    train_stats = (metadata or {}).get("training_numeric_summary", {})
    default_type = selected_machine["quality_type"] if selected_machine else "M"
    default_air = (
        float(selected_machine["air_temp_k"])
        if selected_machine
        else float(train_stats.get("Air temperature [K]", {}).get("median", 300.1))
    )
    default_proc = (
        float(selected_machine["process_temp_k"])
        if selected_machine
        else float(train_stats.get("Process temperature [K]", {}).get("median", 310.1))
    )
    default_speed = (
        float(selected_machine["rotational_speed_rpm"])
        if selected_machine
        else float(train_stats.get("Rotational speed [rpm]", {}).get("median", 1503.0))
    )
    default_torque = (
        float(selected_machine["torque_nm"])
        if selected_machine
        else float(train_stats.get("Torque [Nm]", {}).get("median", 40.1))
    )
    default_wear = (
        float(selected_machine["tool_wear_min"])
        if selected_machine
        else float(train_stats.get("Tool wear [min]", {}).get("median", 107.0))
    )

    with st.form("ai_prediction_form"):
        st.markdown('<div class="panel-header">Model-Supported Operating Parameters (AI4I 2020 Features)</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            product_type = st.selectbox(
                "Product Quality Type (`Type`)",
                options=list(VALID_PRODUCT_TYPES),
                index=list(VALID_PRODUCT_TYPES).index(default_type),
                help=FEATURE_METADATA["Type"]["description"],
            )
            air_temp = st.number_input(
                "Air temperature [K]",
                min_value=float(FEATURE_METADATA["Air temperature [K]"]["min_valid"]),
                max_value=float(FEATURE_METADATA["Air temperature [K]"]["max_valid"]),
                value=default_air,
                step=0.1,
                format="%.2f",
                help=FEATURE_METADATA["Air temperature [K]"]["description"],
            )
            process_temp = st.number_input(
                "Process temperature [K]",
                min_value=float(FEATURE_METADATA["Process temperature [K]"]["min_valid"]),
                max_value=float(FEATURE_METADATA["Process temperature [K]"]["max_valid"]),
                value=default_proc,
                step=0.1,
                format="%.2f",
                help=FEATURE_METADATA["Process temperature [K]"]["description"],
            )
        with c2:
            rot_speed = st.number_input(
                "Rotational speed [rpm]",
                min_value=float(FEATURE_METADATA["Rotational speed [rpm]"]["min_valid"]),
                max_value=float(FEATURE_METADATA["Rotational speed [rpm]"]["max_valid"]),
                value=default_speed,
                step=10.0,
                format="%.1f",
                help=FEATURE_METADATA["Rotational speed [rpm]"]["description"],
            )
            torque = st.number_input(
                "Torque [Nm]",
                min_value=float(FEATURE_METADATA["Torque [Nm]"]["min_valid"]),
                max_value=float(FEATURE_METADATA["Torque [Nm]"]["max_valid"]),
                value=default_torque,
                step=0.5,
                format="%.2f",
                help=FEATURE_METADATA["Torque [Nm]"]["description"],
            )
            tool_wear = st.number_input(
                "Tool wear [min]",
                min_value=float(FEATURE_METADATA["Tool wear [min]"]["min_valid"]),
                max_value=float(FEATURE_METADATA["Tool wear [min]"]["max_valid"]),
                value=default_wear,
                step=1.0,
                format="%.1f",
                help=FEATURE_METADATA["Tool wear [min]"]["description"],
            )

        if selected_machine:
            st.caption(
                f"Additional sample fleet context for **{selected_machine['machine_id']}** (not passed to AI4I model): "
                f"Vibration `{selected_machine['vibration_mm_s']} mm/s`, "
                f"Pressure `{selected_machine['pressure_bar']} bar`, "
                f"Operating Hours `{selected_machine['operating_hours']} h`."
            )

        b1, b2 = st.columns([1.4, 1.0])
        predict_clicked = b1.form_submit_button("Predict Failure", type="primary", use_container_width=True)
        reset_clicked = b2.form_submit_button("Reset", use_container_width=True)

    if reset_clicked:
        st.session_state.pop("last_prediction_output", None)
        st.rerun()

    if predict_clicked:
        payload = {
            "Type": product_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rot_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
        }
        with st.spinner("Validating parameters and running AI failure inference..."):
            if is_live_model:
                try:
                    result = predict_machine_failure(payload, model=model, metadata=metadata)
                    prob = result["failure_probability"]
                    pred_class = int(result["predicted_class"])
                    risk_cat = risk_category_from_probability(prob, pred_class)
                    output = {
                        "mode": "Live ML Model",
                        "machine_label": selected_opt,
                        "result": result,
                        "risk_category": risk_cat,
                        "priority": _suggested_priority(risk_cat),
                    }
                except Exception as exc:
                    st.error(f"Input validation failed: {exc}")
                    return
            else:
                # Clearly labelled fallback when trained model is absent
                demo_prob = 0.72 if (torque >= 60 or tool_wear >= 200) else 0.12
                pred_class = 1 if demo_prob >= 0.5 else 0
                risk_cat = risk_category_from_probability(demo_prob, pred_class)
                output = {
                    "mode": "Demonstration Mode (Fallback)",
                    "machine_label": selected_opt,
                    "result": {
                        "predicted_class": pred_class,
                        "predicted_label": "Failure" if pred_class == 1 else "Non-Failure",
                        "failure_probability": demo_prob,
                        "non_failure_probability": round(1.0 - demo_prob, 4),
                        "model_name": "Demonstration Mode (No Model Loaded)",
                        "feature_order": FEATURE_COLUMNS,
                        "validated_inputs": payload,
                        "guidance": get_maintenance_guidance(pred_class),
                    },
                    "risk_category": risk_cat,
                    "priority": _suggested_priority(risk_cat),
                }

        st.session_state["last_prediction_output"] = output
        res = output["result"]
        st.session_state["prediction_history"].insert(
            0,
            {
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Machine": selected_opt,
                "Product Type": res["validated_inputs"]["Type"],
                "Air Temp [K]": res["validated_inputs"]["Air temperature [K]"],
                "Process Temp [K]": res["validated_inputs"]["Process temperature [K]"],
                "Speed [rpm]": res["validated_inputs"]["Rotational speed [rpm]"],
                "Torque [Nm]": res["validated_inputs"]["Torque [Nm]"],
                "Tool Wear [min]": res["validated_inputs"]["Tool wear [min]"],
                "Predicted Class": res["predicted_label"],
                "Failure Probability": (
                    f"{res['failure_probability'] * 100:.2f}%"
                    if res["failure_probability"] is not None
                    else "N/A"
                ),
                "Risk Category": output["risk_category"],
                "Recommended Action": res["guidance"]["recommended_actions"][0],
                "Model": res["model_name"],
            },
        )

    latest = st.session_state.get("last_prediction_output")
    if not latest:
        render_empty_state("Ready for Prediction", "Adjust parameters above and click **Predict Failure** to inspect results.")
        return

    res = latest["result"]
    prob_pct = (res["failure_probability"] or 0.0) * 100.0
    guidance = res["guidance"]

    st.divider()
    st.markdown(
        f"### Prediction Result &nbsp; {status_badge_html(res['predicted_label'])} &nbsp; {status_badge_html(latest['risk_category'] + ' Risk')}",
        unsafe_allow_html=True,
    )
    st.caption(f"Inference Mode: **{latest['mode']}** | Model: **{res['model_name']}**")

    left_col, right_col = st.columns([1.2, 1.4])
    with left_col:
        if res["failure_probability"] is not None:
            st.plotly_chart(_build_risk_gauge(prob_pct), use_container_width=True)
        else:
            st.info("Selected model does not provide probability scores.")

    with right_col:
        m1, m2 = st.columns(2)
        m1.metric("Predicted Condition", res["predicted_label"])
        m2.metric("Risk Category", latest["risk_category"])
        st.markdown(f"**Suggested Inspection Priority:** {latest['priority']}")
        st.markdown(f"**Summary:** {guidance['summary']}")
        st.markdown("**Recommended Maintenance Actions:**")
        for item in guidance["recommended_actions"]:
            st.write(f"- {item}")

    st.warning(
        f"{guidance['disclaimer']} This prototype predicts failure risk from operating readings "
        "and does not estimate an exact remaining time-to-failure."
    )

    # Feature contribution context
    fi_items = _load_eval_feature_importance()
    if fi_items:
        with st.expander("Important Model Features & Input Comparison vs. Training Medians"):
            col_fi, col_cmp = st.columns(2)
            with col_fi:
                fi_df = pd.DataFrame(fi_items)
                fi_df.columns = ["Model Feature", "Global Importance (MDI)"]
                st.dataframe(fi_df, use_container_width=True, hide_index=True)
            with col_cmp:
                cmp_rows = []
                for feat in FEATURE_COLUMNS:
                    if feat == "Type":
                        continue
                    entered = res["validated_inputs"][feat]
                    med = train_stats.get(feat, {}).get("median", "N/A")
                    cmp_rows.append(
                        {
                            "Feature": feat,
                            "Entered Value": entered,
                            "Training Median": med,
                        }
                    )
                st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)
