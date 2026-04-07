"""
data_validation.py
------------------
Validates the raw dataset before processing.
Uses simple rule-based checks (Great Expectations style, but lightweight).
Raises ValueError if critical checks fail.
"""

import pandas as pd
from loguru import logger
from dataclasses import dataclass, field
from typing import List


@dataclass
class ValidationReport:
    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def add_error(self, msg: str):
        self.errors.append(msg)
        self.passed = False

    def add_warning(self, msg: str):
        self.warnings.append(msg)

    def summary(self) -> str:
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        lines = [f"Validation {status}"]
        if self.errors:
            lines += [f"  ERROR: {e}" for e in self.errors]
        if self.warnings:
            lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


# Expected schema: column → (min_non_null_pct, dtype_check)
EXPECTED_COLUMNS = [
    "transaction_amount", "time_of_day", "account_age_days",
    "num_transactions_24h", "distance_from_home_km",
    "device_trust_score", "browser_risk_score", "ip_risk_score",
    "merchant_category_code", "card_present", "is_international",
    "velocity_score", "amount_zscore", "hour_sin", "hour_cos",
    "day_of_week", "is_weekend", "prior_fraud_flag",
    "session_duration_sec", "failed_attempts_count",
    "is_fraud",
]


def validate_data(df: pd.DataFrame) -> ValidationReport:
    """
    Run a suite of data quality checks.
    Returns a ValidationReport — caller decides whether to raise or warn.
    """
    report = ValidationReport()

    # 1. Check required columns exist
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        report.add_error(f"Missing required columns: {missing_cols}")

    # 2. Check minimum row count
    if len(df) < 100:
        report.add_error(f"Dataset too small: {len(df)} rows (need ≥ 100)")

    # 3. Check target column
    if "is_fraud" in df.columns:
        unique_vals = set(df["is_fraud"].unique())
        if not unique_vals.issubset({0, 1}):
            report.add_error(f"'is_fraud' must be binary (0/1), found: {unique_vals}")

        fraud_rate = df["is_fraud"].mean()
        if fraud_rate < 0.001:
            report.add_warning(f"Extremely low fraud rate: {fraud_rate:.4%}")
        if fraud_rate > 0.5:
            report.add_warning(f"Unusually high fraud rate: {fraud_rate:.2%} — check data")

    # 4. Check for excessive nulls
    null_pct = df.isnull().mean()
    high_null_cols = null_pct[null_pct > 0.3].index.tolist()
    if high_null_cols:
        report.add_warning(f"Columns with >30% nulls: {high_null_cols}")

    # 5. Check transaction amount is positive
    if "transaction_amount" in df.columns:
        neg_amounts = (df["transaction_amount"] < 0).sum()
        if neg_amounts > 0:
            report.add_warning(f"{neg_amounts} negative transaction amounts found")

    # 6. Check for duplicate rows
    dup_count = df.duplicated().sum()
    if dup_count > 0:
        report.add_warning(f"{dup_count} duplicate rows found")

    logger.info(report.summary())
    return report


def validate_or_raise(df: pd.DataFrame) -> ValidationReport:
    """Validate data; raise ValueError if critical checks fail."""
    report = validate_data(df)
    if not report.passed:
        raise ValueError(f"Data validation failed:\n{report.summary()}")
    return report
