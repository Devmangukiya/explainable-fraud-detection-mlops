"""
prediction_pipeline.py
-----------------------
Loads the trained model + preprocessor + threshold and runs inference
on a single transaction or a batch.

Used by both:
- app.py (FastAPI endpoint)
- Direct script usage: python src/pipeline/prediction_pipeline.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import joblib
from loguru import logger
from src.components.explainability import explain_single_prediction
from src.components.feature_engineering import engineer_features


MODEL_PATH = Path("models/fraud_detector.joblib")
PREPROCESSOR_PATH = Path("models/preprocessor.joblib")
THRESHOLD_PATH = Path("models/threshold.joblib")


class FraudPredictor:
    """
    Encapsulates all inference logic.
    Load once at startup; call .predict() per request.
    """

    def __init__(self):
        logger.info("Loading model artifacts...")
        self.model = joblib.load(MODEL_PATH)
        self.preprocessor = joblib.load(PREPROCESSOR_PATH)
        self.threshold = joblib.load(THRESHOLD_PATH)
        logger.info(f"Model loaded. Decision threshold = {self.threshold:.4f}")

    def predict(self, transaction: dict, explain: bool = True) -> dict:
        """
        Predict whether a transaction is fraudulent.

        Args:
            transaction: dict of feature values (see EXPECTED_FEATURES)
            explain:     if True, compute SHAP explanations

        Returns:
            {
              "fraud_probability": float,
              "is_fraud": bool,
              "threshold_used": float,
              "top_features": dict  (only if explain=True)
            }
        """
        # Convert to DataFrame so feature engineering works
        df = pd.DataFrame([transaction])

        # Apply feature engineering (same as training)
        df = engineer_features(df)

        # Apply preprocessing (scale, impute)
        feature_names = df.columns.tolist()
        X = self.preprocessor.transform(df)

        # Get fraud probability
        fraud_prob = float(self.model.predict_proba(X)[0][1])
        is_fraud = fraud_prob >= self.threshold

        result = {
            "fraud_probability": round(fraud_prob, 6),
            "is_fraud": bool(is_fraud),
            "threshold_used": round(self.threshold, 4),
        }

        # SHAP explanation for this single prediction
        if explain:
            feature_impacts = explain_single_prediction(
                model=self.model,
                input_vector=X,
                feature_names=feature_names,
            )
            # Return top 5 most influential features
            result["top_features"] = dict(list(feature_impacts.items())[:5])

        return result

    def predict_batch(self, transactions: list[dict]) -> list[dict]:
        """Predict on a list of transactions."""
        return [self.predict(t, explain=False) for t in transactions]
