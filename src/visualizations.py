"""Interactive Plotly visualization helpers for the Streamlit dashboard.

Every chart includes explicit titles, axis labels, and physical measurement units.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.data_processing import LEAKAGE_COLUMNS, TARGET_COLUMN

FAILURE_LABEL_MAP = {0: "No Failure (0)", 1: "Failure (1)"}
COLOR_DISCRETE_MAP = {"No Failure (0)": "#2563eb", "Failure (1)": "#dc2626"}


def plot_class_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot the count and percentage of Failure vs Non-Failure records."""
    counts = df[TARGET_COLUMN].value_counts().reindex([0, 1], fill_value=0).reset_index()
    counts.columns = [TARGET_COLUMN, "Count"]
    counts["Class"] = counts[TARGET_COLUMN].map(FAILURE_LABEL_MAP)
    total = counts["Count"].sum()
    counts["Percentage"] = (counts["Count"] / total * 100).round(2)
    counts["Label"] = counts.apply(
        lambda row: f"{int(row['Count']):,} ({row['Percentage']:.2f}%)", axis=1
    )

    fig = px.bar(
        counts,
        x="Class",
        y="Count",
        color="Class",
        text="Label",
        color_discrete_map=COLOR_DISCRETE_MAP,
        title="Machine Failure Class Distribution (Imbalanced Dataset)",
        labels={"Class": "Target Class", "Count": "Number of Machine Records"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, max(counts["Count"].max() * 1.15, 10)])
    return fig


def plot_failure_modes(df: pd.DataFrame) -> go.Figure:
    """Plot counts of individual failure mode flags present in the dataset."""
    mode_descriptions = {
        "TWF": "TWF (Tool Wear)",
        "HDF": "HDF (Heat Dissipation)",
        "PWF": "PWF (Power)",
        "OSF": "OSF (Overstrain)",
        "RNF": "RNF (Random)",
    }
    rows = [
        {"Failure Mode": mode_descriptions[col], "Count": int(df[col].sum())}
        for col in LEAKAGE_COLUMNS
    ]
    mode_df = pd.DataFrame(rows).sort_values("Count", ascending=False)

    fig = px.bar(
        mode_df,
        x="Failure Mode",
        y="Count",
        text="Count",
        color="Count",
        color_continuous_scale="Reds",
        title="Failure Mode Flag Counts (For Dataset Analysis Only — Excluded from Training)",
        labels={"Failure Mode": "Failure Type", "Count": "Number of Records"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(mode_df["Count"].max() * 1.18, 5)])
    return fig


def plot_product_type_distribution(df: pd.DataFrame) -> go.Figure:
    """Plot record counts across Product Quality Types (L, M, H) split by failure class."""
    plot_df = df.copy()
    plot_df["Class"] = plot_df[TARGET_COLUMN].map(FAILURE_LABEL_MAP)
    grouped = (
        plot_df.groupby(["Type", "Class"])
        .size()
        .reset_index(name="Count")
    )
    fig = px.bar(
        grouped,
        x="Type",
        y="Count",
        color="Class",
        barmode="group",
        category_orders={"Type": ["L", "M", "H"]},
        color_discrete_map=COLOR_DISCRETE_MAP,
        title="Records by Product Quality Type (L / M / H) and Failure Status",
        labels={"Type": "Product Quality Type", "Count": "Number of Records"},
    )
    return fig


def plot_feature_distribution(df: pd.DataFrame, feature_name: str) -> go.Figure:
    """Plot histogram and marginal box plot for a numeric operating parameter."""
    plot_df = df[[feature_name, TARGET_COLUMN]].copy()
    plot_df["Class"] = plot_df[TARGET_COLUMN].map(FAILURE_LABEL_MAP)

    fig = px.histogram(
        plot_df,
        x=feature_name,
        color="Class",
        marginal="box",
        barmode="overlay",
        opacity=0.65,
        color_discrete_map=COLOR_DISCRETE_MAP,
        title=f"Distribution of {feature_name} by Failure Status",
        labels={feature_name: feature_name, "count": "Number of Records"},
    )
    return fig


def plot_feature_relationship(
    df: pd.DataFrame,
    x_feature: str,
    y_feature: str,
) -> go.Figure:
    """Plot scatter relationship between two numeric machine parameters."""
    plot_df = df[[x_feature, y_feature, TARGET_COLUMN, "Type"]].copy()
    plot_df["Class"] = plot_df[TARGET_COLUMN].map(FAILURE_LABEL_MAP)

    fig = px.scatter(
        plot_df,
        x=x_feature,
        y=y_feature,
        color="Class",
        symbol="Type",
        opacity=0.65,
        color_discrete_map=COLOR_DISCRETE_MAP,
        title=f"{y_feature} vs {x_feature} Colored by Machine Failure",
        labels={x_feature: x_feature, y_feature: y_feature},
    )
    return fig


def plot_model_comparison(models_metrics: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot grouped bar comparison of held-out test metrics across all candidate models."""
    records = []
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision_failure", "Precision (Failure=1)"),
        ("recall_failure", "Recall (Failure=1)"),
        ("f1_failure", "F1-Score (Failure=1)"),
        ("roc_auc", "ROC-AUC"),
    ]
    for model_name, metrics in models_metrics.items():
        for key, label in metric_keys:
            val = metrics.get(key)
            if val is not None:
                records.append({"Model": model_name, "Metric": label, "Score": float(val)})

    comp_df = pd.DataFrame(records)
    fig = px.bar(
        comp_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".3f",
        title="Model Comparison on Held-Out Test Set (20% Stratified Split)",
        labels={"Metric": "Evaluation Metric", "Score": "Score (0.0 to 1.0)"},
    )
    fig.update_layout(yaxis_range=[0, 1.12])
    return fig


def plot_confusion_matrix_plotly(cm: list[list[int]], model_name: str) -> go.Figure:
    """Render an interactive confusion matrix heatmap."""
    z = np.array(cm)
    labels = ["No Failure (0)", "Failure (1)"]
    text = [[f"{int(val):,}" for val in row] for row in z]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix — {model_name}",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        yaxis_autorange="reversed",
    )
    return fig


def plot_roc_curves(models_metrics: dict[str, dict[str, Any]]) -> go.Figure:
    """Plot ROC curves for all models supporting probability predictions."""
    fig = go.Figure()
    for model_name, metrics in models_metrics.items():
        roc_data = metrics.get("roc_curve")
        auc_val = metrics.get("roc_auc")
        if roc_data is not None and auc_val is not None:
            fig.add_trace(
                go.Scatter(
                    x=roc_data["fpr"],
                    y=roc_data["tpr"],
                    mode="lines",
                    name=f"{model_name} (AUC = {auc_val:.4f})",
                    line={"width": 2.5},
                )
            )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Chance (AUC = 0.5000)",
            line={"dash": "dash", "color": "gray"},
        )
    )
    fig.update_layout(
        title="ROC Curve Comparison (Held-Out Test Set)",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall)",
        xaxis_range=[0, 1],
        yaxis_range=[0, 1.02],
    )
    return fig


def plot_feature_importance_plotly(feature_importance: dict[str, Any], model_name: str) -> go.Figure:
    """Plot horizontal bar chart of feature importances for the selected model."""
    items = list(reversed(feature_importance.get("items", [])))
    imp_df = pd.DataFrame(items)
    fig = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        text_auto=".4f",
        title=f"Feature Importance — {model_name}",
        labels={"importance": feature_importance.get("method", "Importance"), "feature": "Feature"},
        color="importance",
        color_continuous_scale="Blues",
    )
    fig.update_layout(coloraxis_showscale=False)
    return fig
