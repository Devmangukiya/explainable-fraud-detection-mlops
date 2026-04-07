"""
training_pipeline.py
---------------------
Orchestrates the full end-to-end training pipeline:

  Ingest → Validate → Feature Engineer → Preprocess →
  Train → Evaluate → Explain → Save

Run this script to train from scratch:
    python src/pipeline/training_pipeline.py
"""

import sys
from pathlib import Path

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
from loguru import logger
from src.components.data_ingestion import ingest_data
from src.components.data_validation import validate_or_raise
from src.components.feature_engineering import engineer_features
from src.components.data_preprocessing import preprocess
from src.components.model_training import train_model
from src.components.model_evaluation import evaluate_model
from src.components.explainability import generate_shap_explanations


def run_training_pipeline(
    use_smote: bool = False,
    n_iter: int = 10,
):
    """
    Execute all pipeline stages sequentially.
    Args:
        use_smote:  If True, use SMOTE oversampling instead of scale_pos_weight
        n_iter:     Number of hyperparameter search iterations (more = slower but better)
    """
    logger.info("=" * 60)
    logger.info("🚀 FRAUD DETECTION TRAINING PIPELINE STARTED")
    logger.info("=" * 60)

    # ── Stage 1: Data Ingestion ──────────────────────────────────
    logger.info("\n[Stage 1/6] Data Ingestion")
    df = ingest_data()

    # ── Stage 2: Data Validation ─────────────────────────────────
    logger.info("\n[Stage 2/6] Data Validation")
    validate_or_raise(df)

    # ── Stage 3: Feature Engineering ─────────────────────────────
    logger.info("\n[Stage 3/6] Feature Engineering")
    df = engineer_features(df)

    # ── Stage 4: Preprocessing ───────────────────────────────────
    logger.info("\n[Stage 4/6] Preprocessing")
    data = preprocess(df)

    # ── Stage 5: Model Training ───────────────────────────────────
    logger.info("\n[Stage 5/6] Model Training & Hyperparameter Tuning")
    model = train_model(
        X_train=data["X_train"],
        y_train=data["y_train"],
        feature_names=data["feature_names"],
        use_smote=use_smote,
        n_iter=n_iter,
    )

    # ── Stage 6: Evaluation + Threshold Tuning ───────────────────
    logger.info("\n[Stage 6/7] Evaluation & Threshold Tuning")
    metrics = evaluate_model(
        model=model,
        X_test=data["X_test"],
        y_test=data["y_test"],
        feature_names=data["feature_names"],
    )

    # ── Stage 7: SHAP Explanations ───────────────────────────────
    logger.info("\n[Stage 7/7] Generating SHAP Explanations")
    generate_shap_explanations(
        model=model,
        X_test=data["X_test"],
        feature_names=data["feature_names"],
        sample_index=0,  # explain first test sample
    )

    # ── Save threshold for inference ─────────────────────────────
    threshold_path = Path("models/threshold.joblib")
    joblib.dump(metrics["threshold"], threshold_path)
    logger.info(f"Optimal threshold saved → {threshold_path}")

    logger.info("\n" + "=" * 60)
    logger.info("✅ PIPELINE COMPLETE")
    logger.info(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")
    logger.info(f"  PR-AUC   : {metrics['pr_auc']:.4f}")
    logger.info(f"  F1-Score : {metrics['f1']:.4f}")
    logger.info(f"  Threshold: {metrics['threshold']:.4f}")
    logger.info("=" * 60)

    return metrics


if __name__ == "__main__":
    run_training_pipeline(use_smote=False, n_iter=10)
