"""
tests/test_api.py
------------------
Integration tests for the FastAPI endpoints.
Requires a trained model to be present in models/.
Skip gracefully if model doesn't exist yet.

Run with: pytest tests/test_api.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

# Skip all API tests if model artifacts don't exist
MODEL_EXISTS = (
    Path("models/fraud_detector.joblib").exists()
    and Path("models/preprocessor.joblib").exists()
    and Path("models/threshold.joblib").exists()
)

pytestmark = pytest.mark.skipif(
    not MODEL_EXISTS,
    reason="Model artifacts not found — run training_pipeline.py first"
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app import app
    return TestClient(app)


SAMPLE_TRANSACTION = {
    "transaction_amount": 250.75,
    "time_of_day": 0.3,
    "account_age_days": 365.0,
    "num_transactions_24h": 3,
    "distance_from_home_km": 12.5,
    "device_trust_score": 0.85,
    "browser_risk_score": 0.1,
    "ip_risk_score": 0.05,
    "merchant_category_code": 5411.0,
    "card_present": 1,
    "is_international": 0,
    "velocity_score": 0.2,
    "amount_zscore": 0.5,
    "hour_sin": 0.5,
    "hour_cos": 0.86,
    "day_of_week": 2.0,
    "is_weekend": 0,
    "prior_fraud_flag": 0,
    "session_duration_sec": 120.0,
    "failed_attempts_count": 0.0,
    "explain": True,
}

SUSPICIOUS_TRANSACTION = {
    **SAMPLE_TRANSACTION,
    "transaction_amount": 9999.99,
    "is_international": 1,
    "ip_risk_score": 0.95,
    "browser_risk_score": 0.9,
    "prior_fraud_flag": 1,
    "failed_attempts_count": 3.0,
    "account_age_days": 5.0,
}


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
        assert response.json()["model_loaded"] is True

    def test_threshold_endpoint(self, client):
        response = client.get("/threshold")
        assert response.status_code == 200
        threshold = response.json()["threshold"]
        assert 0 < threshold < 1


class TestPredictEndpoint:
    def test_normal_transaction_returns_200(self, client):
        response = client.post("/predict", json=SAMPLE_TRANSACTION)
        assert response.status_code == 200

    def test_response_has_required_fields(self, client):
        response = client.post("/predict", json=SAMPLE_TRANSACTION)
        data = response.json()
        assert "fraud_probability" in data
        assert "is_fraud" in data
        assert "threshold_used" in data

    def test_fraud_probability_in_range(self, client):
        response = client.post("/predict", json=SAMPLE_TRANSACTION)
        prob = response.json()["fraud_probability"]
        assert 0.0 <= prob <= 1.0

    def test_explain_returns_top_features(self, client):
        response = client.post("/predict", json={**SAMPLE_TRANSACTION, "explain": True})
        data = response.json()
        assert "top_features" in data
        assert len(data["top_features"]) > 0

    def test_suspicious_transaction_has_higher_prob(self, client):
        normal_resp = client.post("/predict", json=SAMPLE_TRANSACTION).json()
        suspicious_resp = client.post("/predict", json=SUSPICIOUS_TRANSACTION).json()
        assert suspicious_resp["fraud_probability"] > normal_resp["fraud_probability"]

    def test_invalid_request_returns_422(self, client):
        response = client.post("/predict", json={"invalid_field": 123})
        assert response.status_code == 422


class TestBatchEndpoint:
    def test_batch_prediction(self, client):
        payload = {
            "transactions": [SAMPLE_TRANSACTION, SUSPICIOUS_TRANSACTION]
        }
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2
        assert len(data["predictions"]) == 2
