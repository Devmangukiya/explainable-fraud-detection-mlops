"""
explainability.py
-----------------
Generates SHAP explanations for the trained XGBoost model:

1. Global explanation: Summary plot (feature importance across all test samples)
2. Local explanation:  Waterfall/force plot for a single prediction

SHAP (SHapley Additive exPlanations) answers:
"How much did each feature contribute to THIS prediction?"
"""

import numpy as np
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from loguru import logger
from xgboost import XGBClassifier


PLOTS_DIR = Path("plots")


def generate_shap_explanations(
    model: XGBClassifier,
    X_test: np.ndarray,
    feature_names: list,
    sample_index: int = 0,
    max_display: int = 15,
) -> shap.Explanation:
    """
    Compute SHAP values and save:
    - plots/shap_summary.png  — global feature importance
    - plots/shap_local.png    — local waterfall for one sample

    Returns the shap.Explanation object for further use.
    """
    PLOTS_DIR.mkdir(exist_ok=True)

    logger.info("Computing SHAP values (TreeExplainer for XGBoost)...")

    # TreeExplainer is fast and exact for tree-based models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    # ---- 1. GLOBAL: Beeswarm / Summary Plot ----
    # Shows which features matter most across all predictions
    logger.info("Generating global SHAP summary plot...")

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values.values,
        X_test,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_type="dot",        # beeswarm-style
    )
    plt.title("SHAP Global Feature Importance", fontsize=14, pad=12)
    plt.tight_layout()
    summary_path = PLOTS_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Global SHAP plot saved → {summary_path}")

    # ---- 2. LOCAL: Waterfall Plot for one sample ----
    # Shows why the model predicted fraud (or not) for sample_index
    logger.info(f"Generating local SHAP waterfall for sample index {sample_index}...")

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(shap_values[sample_index], max_display=max_display, show=False)
    plt.title(f"SHAP Local Explanation — Sample #{sample_index}", fontsize=13, pad=12)
    plt.tight_layout()
    local_path = PLOTS_DIR / "shap_local.png"
    plt.savefig(local_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Local SHAP plot saved → {local_path}")

    return shap_values


def explain_single_prediction(
    model: XGBClassifier,
    input_vector: np.ndarray,
    feature_names: list,
) -> dict:
    """
    Explain a single input sample. Used by the API endpoint.
    Returns a dict of {feature_name: shap_value} sorted by importance.
    """
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(input_vector)

    # For binary classification, XGBoost returns a single array
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]  # class 1 = fraud

    shap_vals = np.array(shap_vals).flatten()
    feature_impacts = dict(zip(feature_names, shap_vals.tolist()))

    # Sort by absolute impact (most influential first)
    feature_impacts = dict(
        sorted(feature_impacts.items(), key=lambda x: abs(x[1]), reverse=True)
    )
    return feature_impacts
