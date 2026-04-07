"""
feature_engineering.py
-----------------------
Adds domain-specific engineered features before preprocessing.

Key idea: fraud detection benefits from:
- Interaction terms (e.g., high amount + international = riskier)
- Risk scores combining multiple signals
- Binned/categorized features

All transformations happen BEFORE the train/test split preprocessor,
so they apply to the raw DataFrame directly.
"""

import pandas as pd
import numpy as np
from loguru import logger


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features to the raw DataFrame.
    Returns a new DataFrame with additional columns.
    """
    df = df.copy()

    # --- Interaction features ---
    # High-value international transactions are riskier
    df["high_amount_international"] = (
        (df["transaction_amount"] > df["transaction_amount"].quantile(0.75)).astype(int)
        * df["is_international"]
    )

    # Device + IP risk combined score
    df["combined_risk_score"] = (
        df["device_trust_score"] + df["browser_risk_score"] + df["ip_risk_score"]
    ) / 3

    # --- Velocity features ---
    # Many transactions in 24h with high amount = suspicious
    df["velocity_amount_interaction"] = (
        df["num_transactions_24h"] * df["transaction_amount"]
    )

    # --- Anomaly-style features ---
    # Amount deviation from "normal" (using amount_zscore as proxy)
    df["is_amount_anomaly"] = (df["amount_zscore"].abs() > 2).astype(int)

    # Failed attempts before this transaction = suspicious
    df["has_failed_attempts"] = (df["failed_attempts_count"] > 0).astype(int)

    # New account (< 30 days) making a transaction
    df["is_new_account"] = (df["account_age_days"] < 30).astype(int)

    # Night-time transaction (sin/cos encoding: high hour_sin = ~midnight)
    df["is_night_transaction"] = (df["hour_sin"] > 0.8).astype(int)

    logger.info(f"Feature engineering: {df.shape[1]} total features after engineering")
    return df
