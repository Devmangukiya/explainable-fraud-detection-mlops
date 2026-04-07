"""
data_preprocessing.py
----------------------
Handles:
- Train/test split (stratified to preserve fraud ratio)
- Missing value imputation
- Feature scaling (StandardScaler)
- Saves preprocessor artifact for use at inference time
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


PROCESSED_DATA_DIR = Path("data/processed")
PREPROCESSOR_PATH = Path("models/preprocessor.joblib")
TARGET_COL = "is_fraud"


def split_features_target(df: pd.DataFrame):
    """Separate features (X) from the target label (y)."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def build_preprocessor() -> Pipeline:
    """
    Build a sklearn Pipeline that:
    1. Imputes missing values with the median
    2. Scales all features to zero mean / unit variance
    """
    preprocessor = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return preprocessor


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Full preprocessing pipeline:
    - Split into train/test
    - Fit preprocessor on train, transform both splits
    - Save the fitted preprocessor to disk

    Returns a dict with X_train, X_test, y_train, y_test, feature_names.
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PREPROCESSOR_PATH.parent.mkdir(parents=True, exist_ok=True)

    X, y = split_features_target(df)
    feature_names = X.columns.tolist()

    # Stratified split preserves the fraud ratio in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    logger.info(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}")
    logger.info(f"Train fraud rate: {y_train.mean():.2%} | Test fraud rate: {y_test.mean():.2%}")

    # Fit only on training data to avoid data leakage
    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Save for inference use
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info(f"Preprocessor saved to {PREPROCESSOR_PATH}")

    # Also save processed splits for reproducibility
    pd.DataFrame(X_train_processed, columns=feature_names).to_csv(
        PROCESSED_DATA_DIR / "X_train.csv", index=False
    )
    pd.DataFrame(X_test_processed, columns=feature_names).to_csv(
        PROCESSED_DATA_DIR / "X_test.csv", index=False
    )
    y_train.reset_index(drop=True).to_csv(PROCESSED_DATA_DIR / "y_train.csv", index=False)
    y_test.reset_index(drop=True).to_csv(PROCESSED_DATA_DIR / "y_test.csv", index=False)

    return {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train.values,
        "y_test": y_test.values,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
    }
