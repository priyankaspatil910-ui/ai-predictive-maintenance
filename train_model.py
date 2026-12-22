"""Model training, evaluation, comparison, and artifact serialization pipeline.

Trains a DummyClassifier baseline alongside Logistic Regression and Random Forest
inside leak-free Scikit-learn Pipelines, evaluates all candidates on the same
held-out stratified test set, selects the best model objectively, verifies
serialization round-trip fidelity, and exports evaluation metrics and plots.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_processing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    VALID_PRODUCT_TYPES,
    load_raw_dataset,
    prepare_features_and_target,
    run_data_pipeline,
)

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
EVAL_RESULTS_PATH = PROJECT_ROOT / "outputs" / "evaluation_results.json"
CONFUSION_MATRIX_PLOT_PATH = PROJECT_ROOT / "outputs" / "confusion_matrix.png"
FEATURE_IMPORTANCE_PLOT_PATH = PROJECT_ROOT / "outputs" / "feature_importance.png"
ROC_CURVE_PLOT_PATH = PROJECT_ROOT / "outputs" / "roc_curve.png"

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2


def build_preprocessor() -> ColumnTransformer:
    """Create the ColumnTransformer for categorical and numeric features."""
    categorical_transformer = OneHotEncoder(
        categories=[list(VALID_PRODUCT_TYPES)],
        handle_unknown="ignore",
        sparse_output=False,
    )
    numeric_transformer = StandardScaler()

    return ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numeric_transformer, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create candidate ML pipelines using identical preprocessing."""
    candidates = {
        "DummyClassifier (Most Frequent Baseline)": DummyClassifier(
            strategy="most_frequent",
            random_state=random_state,
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest Classifier (Balanced)": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        for name, estimator in candidates.items()
    }


def evaluate_pipeline(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    classes = list(pipeline.classes_)
    pos_index = classes.index(1) if 1 in classes else -1
    y_prob = (
        pipeline.predict_proba(X_test)[:, pos_index]
        if hasattr(pipeline, "predict_proba") and pos_index >= 0
        else None
    )

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Failure (0)", "Failure (1)"],
        output_dict=True,
        zero_division=0,
    )

    roc_auc: float | None = None
    roc_points: dict[str, list[float]] | None = None
    if y_prob is not None and len(np.unique(y_test)) > 1:
        roc_auc = round(float(roc_auc_score(y_test, y_prob)), 4)
        fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=1)
        roc_points = {
            "fpr": [round(float(val), 5) for val in fpr],
            "tpr": [round(float(val), 5) for val in tpr],
        }

    return {
        "model_name": name,
        "accuracy": round(acc, 4),
        "precision_failure": round(prec, 4),
        "recall_failure": round(rec, 4),
        "f1_failure": round(f1, 4),
        "roc_auc": roc_auc,
        "confusion_matrix": cm,
        "classification_report": report,
        "roc_curve": roc_points,
    }


def extract_feature_importance(pipeline: Pipeline) -> dict[str, Any]:
    """Extract readable feature importances or normalized coefficient magnitudes."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    raw_names = list(preprocessor.get_feature_names_out())
    clean_names = [name.split("__", 1)[1] if "__" in name else name for name in raw_names]

    if hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_, dtype=float)
        method = "Mean Decrease in Impurity (Random Forest)"
    elif hasattr(classifier, "coef_"):
        coefs = np.abs(np.asarray(classifier.coef_[0], dtype=float))
        total = float(coefs.sum())
        values = coefs / total if total > 0 else coefs
        method = "Normalized Absolute Standardized Coefficient (Logistic Regression)"
    else:
        return {"supported": False, "method": "Not supported", "items": []}

    items = [
        {"feature": feat, "importance": round(float(val), 6)}
        for feat, val in sorted(zip(clean_names, values), key=lambda pair: pair[1], reverse=True)
    ]
    return {"supported": True, "method": method, "items": items}


def _save_evaluation_plots(
    all_metrics: dict[str, dict[str, Any]],
    best_model_name: str,
    feature_importance_info: dict[str, Any],
    cm_path: Path,
    fi_path: Path,
    roc_path: Path,
) -> None:
    """Render static Matplotlib diagnostic plots for reporting and documentation."""
    cm_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    best_cm = np.array(all_metrics[best_model_name]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=best_cm,
        display_labels=["No Failure (0)", "Failure (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix — {best_model_name}")
    plt.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)

    # 2. Feature Importance
    if feature_importance_info.get("supported") and feature_importance_info["items"]:
        items = list(reversed(feature_importance_info["items"]))
        labels = [item["feature"] for item in items]
        scores = [item["importance"] for item in items]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(labels, scores, color="#2563eb")
        ax.set_xlabel("Relative Importance Score")
        ax.set_title(f"Feature Importance — {best_model_name}")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        plt.tight_layout()
        fig.savefig(fi_path, dpi=150)
        plt.close(fig)

    # 3. ROC Curves comparison
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for model_name, metrics in all_metrics.items():
        roc_data = metrics.get("roc_curve")
        auc_val = metrics.get("roc_auc")
        if roc_data is not None and auc_val is not None:
            ax.plot(
                roc_data["fpr"],
                roc_data["tpr"],
                linewidth=2,
                label=f"{model_name} (AUC = {auc_val:.4f})",
            )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve Comparison (Held-Out Test Set)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(
    data_path: Path | str = PROCESSED_DATA_PATH,
    raw_path: Path | str = RAW_DATA_PATH,
    model_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
    eval_results_path: Path | str = EVAL_RESULTS_PATH,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
) -> dict[str, Any]:
    """Run the full training, evaluation, model selection, and verification workflow."""
    processed_file = Path(data_path)
    if processed_file.exists():
        df = pd.read_csv(processed_file)
    else:
        raw_df = load_raw_dataset(raw_path)
        df, _ = run_data_pipeline(raw_path=raw_path, processed_path=processed_file)

    X, y = prepare_features_and_target(df)

    # Stratified split BEFORE any preprocessing fitting to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipelines = build_candidate_pipelines(random_state=random_state)
    fitted_pipelines: dict[str, Pipeline] = {}
    evaluation_metrics: dict[str, dict[str, Any]] = {}

    for model_name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        fitted_pipelines[model_name] = pipeline
        evaluation_metrics[model_name] = evaluate_pipeline(model_name, pipeline, X_test, y_test)

    # Select best non-baseline model by Failure-class F1, then Recall, then ROC-AUC
    non_baseline_names = [
        name for name in evaluation_metrics if not name.startswith("DummyClassifier")
    ]
    best_model_name = max(
        non_baseline_names,
        key=lambda name: (
            evaluation_metrics[name]["f1_failure"],
            evaluation_metrics[name]["recall_failure"],
            evaluation_metrics[name]["roc_auc"] or 0.0,
        ),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    # Save fitted pipeline and verify round-trip prediction equivalence
    model_out = Path(model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_out)

    loaded_pipeline: Pipeline = joblib.load(model_out)
    preds_match = bool(np.array_equal(loaded_pipeline.predict(X_test), best_pipeline.predict(X_test)))
    probs_match = bool(
        np.allclose(loaded_pipeline.predict_proba(X_test), best_pipeline.predict_proba(X_test))
    )
    if not (preds_match and probs_match):
        raise RuntimeError(
            "Model serialization verification failed: loaded model predictions differ from fitted model."
        )

    feature_importance_info = extract_feature_importance(best_pipeline)

    # Compute training-only numeric summaries for UI defaults (avoiding test leakage)
    train_numeric_stats = {
        col: {
            "min": round(float(X_train[col].min()), 4),
            "max": round(float(X_train[col].max()), 4),
            "median": round(float(X_train[col].median()), 4),
            "mean": round(float(X_train[col].mean()), 4),
        }
        for col in NUMERIC_FEATURES
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    metadata: dict[str, Any] = {
        "selected_model_name": best_model_name,
        "selection_criterion": "Highest Failure-class (1) F1-score, tie-broken by Recall and ROC-AUC on held-out test set",
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "valid_product_types": list(VALID_PRODUCT_TYPES),
        "target_column": TARGET_COLUMN,
        "classes": [int(c) for c in best_pipeline.classes_],
        "random_state": random_state,
        "test_size": test_size,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_failure_count": int(y_train.sum()),
        "test_failure_count": int(y_test.sum()),
        "training_numeric_summary": train_numeric_stats,
        "trained_at_utc": trained_at,
        "serialization_verified": True,
    }

    metadata_out = Path(metadata_path)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)
    metadata_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    eval_payload: dict[str, Any] = {
        "trained_at_utc": trained_at,
        "random_state": random_state,
        "test_size": test_size,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_class_counts": {
            "non_failure_0": int((y_train == 0).sum()),
            "failure_1": int((y_train == 1).sum()),
        },
        "test_class_counts": {
            "non_failure_0": int((y_test == 0).sum()),
            "failure_1": int((y_test == 1).sum()),
        },
        "selected_model_name": best_model_name,
        "selection_criterion": metadata["selection_criterion"],
        "serialization_verified": True,
        "feature_columns": FEATURE_COLUMNS,
        "models": evaluation_metrics,
        "feature_importance": feature_importance_info,
    }

    eval_out = Path(eval_results_path)
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(eval_payload, indent=2), encoding="utf-8")

    # Save static plots in outputs/ when writing to default output directory
    output_dir = eval_out.parent
    _save_evaluation_plots(
        all_metrics=evaluation_metrics,
        best_model_name=best_model_name,
        feature_importance_info=feature_importance_info,
        cm_path=output_dir / CONFUSION_MATRIX_PLOT_PATH.name,
        fi_path=output_dir / FEATURE_IMPORTANCE_PLOT_PATH.name,
        roc_path=output_dir / ROC_CURVE_PLOT_PATH.name,
    )

    return eval_payload


if __name__ == "__main__":
    results = train_and_evaluate()
    print("=== Model Training & Evaluation Complete ===")
    print(f"Selected Model: {results['selected_model_name']}")
    print(f"Serialization Verified: {results['serialization_verified']}")
    print("\nHeld-Out Test Set Comparison:")
    for name, metrics in results["models"].items():
        print(
            f"- {name}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Precision(1)={metrics['precision_failure']:.4f}, "
            f"Recall(1)={metrics['recall_failure']:.4f}, "
            f"F1(1)={metrics['f1_failure']:.4f}, "
            f"ROC-AUC={metrics['roc_auc']}"
        )
