"""
data_ingestion.py
-----------------
Downloads or loads the dataset and saves it to data/raw/.
Using the IEEE-CIS Fraud Detection dataset format (synthetic version
via sklearn or a small Kaggle-style CSV).

For local/demo use, we generate a synthetic fraud dataset so the
project runs without downloading anything.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger
from sklearn.datasets import make_classification


RAW_DATA_PATH = Path("data/raw/transactions.csv")


def generate_synthetic_data(n_samples: int = 50_000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic financial transactions dataset.
    Class 0 = legitimate, Class 1 = fraud (~2% fraud rate).

    Features mimic real fraud datasets:
    - transaction amount, time, device/browser info, distance, etc.
    """
    rng = np.random.default_rng(random_state)

    X, y = make_classification(
        n_samples=n_samples,
        n_features=20,
        n_informative=12,
        n_redundant=4,
        n_clusters_per_class=2,
        weights=[0.98, 0.02],   # ~2% fraud — realistic imbalance
        flip_y=0.001,
        random_state=random_state,
    )

    # Give columns meaningful names
    col_names = [
        "transaction_amount", "time_of_day", "account_age_days",
        "num_transactions_24h", "distance_from_home_km",
        "device_trust_score", "browser_risk_score", "ip_risk_score",
        "merchant_category_code", "card_present", "is_international",
        "velocity_score", "amount_zscore", "hour_sin", "hour_cos",
        "day_of_week", "is_weekend", "prior_fraud_flag",
        "session_duration_sec", "failed_attempts_count",
    ]

    df = pd.DataFrame(X, columns=col_names)

    # Make some columns more interpretable
    df["transaction_amount"] = np.abs(df["transaction_amount"]) * 500 + 10
    df["account_age_days"] = np.abs(df["account_age_days"]) * 100 + 1
    df["num_transactions_24h"] = (np.abs(df["num_transactions_24h"]) * 5).astype(int)
    df["card_present"] = (df["card_present"] > 0).astype(int)
    df["is_international"] = (df["is_international"] > 0.5).astype(int)
    df["is_weekend"] = (df["is_weekend"] > 0).astype(int)
    df["prior_fraud_flag"] = (df["prior_fraud_flag"] > 1.5).astype(int)

    df["is_fraud"] = y
    return df


def ingest_data(force_regenerate: bool = False) -> pd.DataFrame:
    """
    Main ingestion entry point.
    - If raw data exists, load it.
    - Otherwise, generate synthetic data and save it.
    """
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if RAW_DATA_PATH.exists() and not force_regenerate:
        logger.info(f"Loading existing data from {RAW_DATA_PATH}")
        df = pd.read_csv(RAW_DATA_PATH)
    else:
        logger.info("Generating synthetic fraud dataset...")
        df = generate_synthetic_data()
        df.to_csv(RAW_DATA_PATH, index=False)
        logger.info(f"Saved {len(df):,} rows to {RAW_DATA_PATH}")

    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Fraud rate: {df['is_fraud'].mean():.2%}")
    return df
