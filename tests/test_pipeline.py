"""
tests/test_pipeline.py
-----------------------
Unit tests for core pipeline components.
Run with: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import numpy as np
import pandas as pd
from src.components.data_ingestion import generate_synthetic_data
from src.components.data_validation import validate_data, validate_or_raise, ValidationReport
from src.components.feature_engineering import engineer_features
from src.components.data_preprocessing import preprocess, split_features_target


# ── Fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def small_df():
    """500-row synthetic dataset for fast tests."""
    return generate_synthetic_data(n_samples=500, random_state=0)


@pytest.fixture
def engineered_df(small_df):
    return engineer_features(small_df)


# ── Data Ingestion ────────────────────────────────────────────────

class TestDataIngestion:
    def test_generates_correct_shape(self, small_df):
        assert len(small_df) == 500
        assert "is_fraud" in small_df.columns

    def test_has_fraud_samples(self, small_df):
        assert small_df["is_fraud"].sum() > 0, "No fraud samples generated"

    def test_transaction_amount_positive(self, small_df):
        assert (small_df["transaction_amount"] > 0).all()

    def test_binary_target(self, small_df):
        assert set(small_df["is_fraud"].unique()).issubset({0, 1})


# ── Data Validation ───────────────────────────────────────────────

class TestDataValidation:
    def test_valid_data_passes(self, small_df):
        report = validate_data(small_df)
        assert report.passed

    def test_missing_column_fails(self, small_df):
        bad_df = small_df.drop(columns=["transaction_amount"])
        report = validate_data(bad_df)
        assert not report.passed
        assert any("Missing" in e for e in report.errors)

    def test_too_few_rows_fails(self, small_df):
        tiny_df = small_df.head(5)
        report = validate_data(tiny_df)
        assert not report.passed

    def test_non_binary_target_fails(self, small_df):
        bad_df = small_df.copy()
        bad_df["is_fraud"] = 2  # invalid
        report = validate_data(bad_df)
        assert not report.passed

    def test_validate_or_raise_on_valid(self, small_df):
        # Should not raise
        validate_or_raise(small_df)

    def test_validate_or_raise_on_invalid(self, small_df):
        bad_df = small_df.head(5)
        with pytest.raises(ValueError):
            validate_or_raise(bad_df)


# ── Feature Engineering ───────────────────────────────────────────

class TestFeatureEngineering:
    def test_adds_new_columns(self, small_df, engineered_df):
        assert engineered_df.shape[1] > small_df.shape[1]

    def test_expected_engineered_cols_present(self, engineered_df):
        expected = [
            "combined_risk_score",
            "high_amount_international",
            "velocity_amount_interaction",
            "is_amount_anomaly",
            "is_new_account",
        ]
        for col in expected:
            assert col in engineered_df.columns, f"Missing column: {col}"

    def test_no_nans_introduced(self, engineered_df):
        # Feature engineering should not introduce NaNs
        assert engineered_df.isnull().sum().sum() == 0

    def test_binary_flags_are_0_or_1(self, engineered_df):
        binary_cols = ["is_amount_anomaly", "is_new_account", "has_failed_attempts",
                       "is_night_transaction", "high_amount_international"]
        for col in binary_cols:
            assert set(engineered_df[col].unique()).issubset({0, 1}), f"{col} is not binary"


# ── Preprocessing ─────────────────────────────────────────────────

class TestPreprocessing:
    def test_split_preserves_rows(self, engineered_df):
        X, y = split_features_target(engineered_df)
        assert len(X) == len(y) == len(engineered_df)
        assert "is_fraud" not in X.columns

    def test_preprocess_output_shapes(self, engineered_df, tmp_path, monkeypatch):
        # Redirect output paths to tmp_path
        import src.components.data_preprocessing as dp
        monkeypatch.setattr(dp, "PROCESSED_DATA_DIR", tmp_path / "processed")
        monkeypatch.setattr(dp, "PREPROCESSOR_PATH", tmp_path / "preprocessor.joblib")

        data = preprocess(engineered_df, test_size=0.2)
        n_train = int(len(engineered_df) * 0.8)
        n_test = len(engineered_df) - n_train

        assert data["X_train"].shape[0] == pytest.approx(n_train, abs=5)
        assert data["X_test"].shape[0] == pytest.approx(n_test, abs=5)

    def test_preprocessor_scales_data(self, engineered_df, tmp_path, monkeypatch):
        import src.components.data_preprocessing as dp
        monkeypatch.setattr(dp, "PROCESSED_DATA_DIR", tmp_path / "processed")
        monkeypatch.setattr(dp, "PREPROCESSOR_PATH", tmp_path / "preprocessor.joblib")

        data = preprocess(engineered_df)
        # After StandardScaler, mean ≈ 0, std ≈ 1 across features
        col_means = np.abs(data["X_train"].mean(axis=0))
        assert col_means.mean() < 0.5, "Data not properly scaled (mean too far from 0)"
