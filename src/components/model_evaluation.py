"""
model_evaluation.py
--------------------
Evaluates the trained model with:
- Standard metrics: ROC-AUC, Precision, Recall, F1
- Threshold tuning: finds the best threshold for fraud detection
  (default 0.5 is rarely optimal for imbalanced data)
- Confusion matrix + classification report
- Logs everything to MLflow
"""

import numpy as np
import pandas as pd
import mlflow
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from loguru import logger
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, f1_score,
    classification_report, confusion_matrix,
    average_precision_score, roc_curve,
)
from xgboost import XGBClassifier


PLOTS_DIR = Path("plots")


def find_best_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Find the probability threshold that maximizes F1-score.
    In fraud detection, catching more fraud (recall) is often more important
    than reducing false alarms — adjust the scoring function as needed.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    # F1 = harmonic mean of precision and recall
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)

    best_idx = np.argmax(f1_scores[:-1])  # last element has no threshold
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    logger.info(f"Best threshold: {best_threshold:.4f} (F1={best_f1:.4f})")
    return float(best_threshold)


def evaluate_model(
    model: XGBClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
    threshold: float = None,
) -> dict:
    """
    Full evaluation pipeline.
    If threshold is None, auto-tunes it via F1 maximization.
    Returns a dict of all metrics.
    """
    PLOTS_DIR.mkdir(exist_ok=True)

    # Get probability scores (column 1 = fraud probability)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Auto-tune threshold if not provided
    if threshold is None:
        threshold = find_best_threshold(y_test, y_proba)

    # Apply threshold to get hard predictions
    y_pred = (y_proba >= threshold).astype(int)

    # --- Compute metrics ---
    roc_auc = roc_auc_score(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)  # PR-AUC
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Legit", "Fraud"])
    cm = confusion_matrix(y_test, y_pred)

    logger.info(f"\nROC-AUC: {roc_auc:.4f} | PR-AUC: {avg_precision:.4f}")
    logger.info(f"F1 @ threshold={threshold:.4f}: {f1:.4f}")
    logger.info(f"\n{report}")

    # --- Plot: ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, color="#e63946", lw=2, label=f"ROC AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # --- Plot: Confusion Matrix ---
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
        xticklabels=["Legit", "Fraud"],
        yticklabels=["Legit", "Fraud"],
    )
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_title(f"Confusion Matrix (threshold={threshold:.2f})")

    plt.tight_layout()
    eval_plot_path = PLOTS_DIR / "evaluation_metrics.png"
    plt.savefig(eval_plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Evaluation plots saved to {eval_plot_path}")

    # --- Log to MLflow ---
    with mlflow.start_run(run_name="evaluation", nested=True):
        mlflow.log_metric("test_roc_auc", roc_auc)
        mlflow.log_metric("test_pr_auc", avg_precision)
        mlflow.log_metric("test_f1", f1)
        mlflow.log_metric("best_threshold", threshold)
        mlflow.log_artifact(str(eval_plot_path))

    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": avg_precision,
        "f1": f1,
        "threshold": threshold,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    return metrics
