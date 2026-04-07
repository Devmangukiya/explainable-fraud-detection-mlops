"""
app.py
------
FastAPI application exposing the fraud detection model as a REST API.

Endpoints:
    POST /predict       — single transaction prediction
    POST /predict/batch — batch predictions
    GET  /health        — health check
    GET  /threshold     — current decision threshold

Run locally:
    uvicorn app:app --reload --port 8000
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve()))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from loguru import logger
from src.pipeline.prediction_pipeline import FraudPredictor


# ── App setup ────────────────────────────────────────────────────
app = FastAPI(
    title="Fraud Detection API",
    description="Explainable fraud detection using XGBoost + SHAP",
    version="1.0.0",
)

# Load model once at startup (not per-request)
predictor: Optional[FraudPredictor] = None


@app.on_event("startup")
async def load_model():
    global predictor
    logger.info("Loading fraud detection model...")
    predictor = FraudPredictor()
    logger.info("Model ready ✅")


# ── Request / Response schemas ───────────────────────────────────

class TransactionRequest(BaseModel):
    """
    A single financial transaction.
    All fields must match training feature names.
    """
    transaction_amount: float = Field(..., example=250.75, description="Transaction amount in USD")
    time_of_day: float = Field(..., example=0.3, description="Normalized time (0=midnight, 1=midnight next day)")
    account_age_days: float = Field(..., example=365.0)
    num_transactions_24h: int = Field(..., example=3)
    distance_from_home_km: float = Field(..., example=12.5)
    device_trust_score: float = Field(..., example=0.85)
    browser_risk_score: float = Field(..., example=0.1)
    ip_risk_score: float = Field(..., example=0.05)
    merchant_category_code: float = Field(..., example=5411.0)
    card_present: int = Field(..., example=1, description="1 if physical card used")
    is_international: int = Field(..., example=0, description="1 if foreign transaction")
    velocity_score: float = Field(..., example=0.2)
    amount_zscore: float = Field(..., example=0.5)
    hour_sin: float = Field(..., example=0.5)
    hour_cos: float = Field(..., example=0.86)
    day_of_week: float = Field(..., example=2.0)
    is_weekend: int = Field(..., example=0)
    prior_fraud_flag: int = Field(..., example=0)
    session_duration_sec: float = Field(..., example=120.0)
    failed_attempts_count: float = Field(..., example=0.0)
    explain: bool = Field(default=True, description="Return SHAP feature attributions")


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold_used: float
    top_features: Optional[dict] = None


class BatchRequest(BaseModel):
    transactions: list[TransactionRequest]


# ── Endpoints ────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Check if the API is running and model is loaded."""
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
    }


@app.get("/threshold")
def get_threshold():
    """Return the current decision threshold."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"threshold": predictor.threshold}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TransactionRequest):
    """
    Predict fraud probability for a single transaction.
    
    Returns fraud_probability (0–1) and whether it exceeds the threshold.
    If explain=True, also returns top SHAP feature attributions.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    transaction_dict = request.model_dump(exclude={"explain"})

    try:
        result = predictor.predict(transaction_dict, explain=request.explain)
        return PredictionResponse(**result)
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
def predict_batch(request: BatchRequest):
    """Predict fraud for a list of transactions (no SHAP for speed)."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    transactions = [t.model_dump(exclude={"explain"}) for t in request.transactions]
    results = predictor.predict_batch(transactions)
    return {"predictions": results, "count": len(results)}
