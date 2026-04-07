# 🛡️ Explainable Fraud Detection System

A production-ready fraud detection pipeline using XGBoost, SHAP explanations, MLflow tracking, DVC versioning, and a FastAPI serving layer.

---

## 📊 Results (on Synthetic Dataset)

| Metric | Score |
|--------|-------|
| ROC-AUC | **0.9847** |
| PR-AUC | **0.8751** |
| F1-Score | **0.8278** |
| Optimal Threshold | **0.4768** |
| Fraud Rate | ~2% (realistic) |

---

## 🗂️ Project Structure

```
fraud_detection/
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       # Load/generate dataset
│   │   ├── data_validation.py      # Schema + quality checks
│   │   ├── feature_engineering.py  # Domain feature creation
│   │   ├── data_preprocessing.py   # Split, scale, impute
│   │   ├── model_training.py       # XGBoost + HPO + MLflow
│   │   ├── model_evaluation.py     # Metrics + threshold tuning
│   │   └── explainability.py       # SHAP global + local plots
│   ├── pipeline/
│   │   ├── training_pipeline.py    # Full train orchestrator
│   │   └── prediction_pipeline.py  # Inference class
│   └── utils/
│       └── logger.py               # Loguru setup
├── tests/
│   ├── test_pipeline.py            # Unit tests (17 tests)
│   └── test_api.py                 # API integration tests
├── data/
│   ├── raw/                        # transactions.csv (DVC tracked)
│   └── processed/                  # Train/test splits
├── models/                         # Saved artifacts
│   ├── fraud_detector.joblib
│   ├── preprocessor.joblib
│   └── threshold.joblib
├── plots/                          # SHAP + evaluation plots
│   ├── shap_summary.png
│   ├── shap_local.png
│   └── evaluation_metrics.png
├── .github/workflows/ci.yml        # GitHub Actions CI/CD
├── app.py                          # FastAPI application
├── dvc.yaml                        # DVC pipeline stages
├── params.yaml                     # Tunable parameters
├── Dockerfile
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourname/fraud-detection.git
cd fraud-detection

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python src/pipeline/training_pipeline.py
```

This runs all 7 stages automatically:
- Generates 50K synthetic transactions (~2% fraud rate)
- Validates data quality
- Engineers domain features
- Preprocesses (stratified split + scaling)
- Trains XGBoost with RandomizedSearchCV (10 iterations, 3-fold CV)
- Auto-tunes decision threshold via F1 maximization
- Generates SHAP plots

**Expected output:**
```
✅ PIPELINE COMPLETE
  ROC-AUC  : 0.9847
  PR-AUC   : 0.8751
  F1-Score : 0.8278
  Threshold: 0.4768
```

### 3. Start the API

```bash
uvicorn app:app --reload --port 8000
```

API docs available at: http://localhost:8000/docs

### 4. Run Tests

```bash
pytest tests/ -v
```

---

## 🌐 API Reference

### `POST /predict`

Predict fraud probability for a single transaction.

**Request:**
```json
{
  "transaction_amount": 9999.99,
  "time_of_day": 0.1,
  "account_age_days": 5.0,
  "num_transactions_24h": 12,
  "distance_from_home_km": 8500.0,
  "device_trust_score": -1.2,
  "browser_risk_score": 0.95,
  "ip_risk_score": 0.90,
  "merchant_category_code": 5411.0,
  "card_present": 0,
  "is_international": 1,
  "velocity_score": 2.1,
  "amount_zscore": 3.5,
  "hour_sin": 0.98,
  "hour_cos": -0.2,
  "day_of_week": 6.0,
  "is_weekend": 1,
  "prior_fraud_flag": 1,
  "session_duration_sec": 8.0,
  "failed_attempts_count": 3.0,
  "explain": true
}
```

**Response:**
```json
{
  "fraud_probability": 0.9134,
  "is_fraud": true,
  "threshold_used": 0.4768,
  "top_features": {
    "prior_fraud_flag": 1.823,
    "ip_risk_score": 1.541,
    "amount_zscore": 1.102,
    "combined_risk_score": 0.987,
    "is_international": 0.876
  }
}
```

### `POST /predict/batch`

```json
{
  "transactions": [
    { ... transaction 1 ... },
    { ... transaction 2 ... }
  ]
}
```

### `GET /health`

```json
{ "status": "ok", "model_loaded": true }
```

### `GET /threshold`

```json
{ "threshold": 0.4768 }
```

**cURL example:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transaction_amount": 250.75, "time_of_day": 0.3, "account_age_days": 365.0,
       "num_transactions_24h": 3, "distance_from_home_km": 12.5,
       "device_trust_score": 0.85, "browser_risk_score": 0.1, "ip_risk_score": 0.05,
       "merchant_category_code": 5411.0, "card_present": 1, "is_international": 0,
       "velocity_score": 0.2, "amount_zscore": 0.5, "hour_sin": 0.5, "hour_cos": 0.86,
       "day_of_week": 2.0, "is_weekend": 0, "prior_fraud_flag": 0,
       "session_duration_sec": 120.0, "failed_attempts_count": 0.0, "explain": true}'
```

---

## 📈 MLflow Experiment Tracking

```bash
mlflow ui --port 5000
```

Open http://localhost:5000 to view:
- All hyperparameter combinations tried
- CV AUC scores per run
- Best model parameters
- Saved model artifact

---

## 🗄️ DVC Dataset Versioning

```bash
# Initialize DVC (first time)
dvc init
dvc remote add -d localremote /tmp/dvc-remote

# Track the dataset
dvc add data/raw/transactions.csv
git add data/raw/transactions.csv.dvc .gitignore
git commit -m "Track dataset with DVC"

# Push to remote
dvc push

# Reproduce the full pipeline
dvc repro

# Visualize pipeline DAG
dvc dag
```

---

## 🔍 SHAP Explanations

After training, two plots are saved in `plots/`:

**`shap_summary.png`** — Global feature importance (beeswarm plot)
- Each dot = one test sample
- X-axis = SHAP value (impact on fraud prediction)
- Color = feature value (red=high, blue=low)

**`shap_local.png`** — Local explanation for sample #0
- Waterfall plot showing exactly why the model predicted fraud (or not)
- Each bar = one feature's contribution

---

## 🐳 Docker

```bash
# Build (after training so model artifacts exist)
docker build -t fraud-detection:latest .

# Run
docker run -p 8000:8000 fraud-detection:latest

# Or mount models from host (no rebuild needed after retraining)
docker run -p 8000:8000 -v $(pwd)/models:/app/models fraud-detection:latest
```

---

## ⚙️ Configuration

Edit `params.yaml` to tune training without touching code:

```yaml
data:
  n_samples: 50000      # dataset size
  test_size: 0.2

training:
  use_smote: false       # set true for SMOTE instead of scale_pos_weight
  n_iter: 20             # more iterations = better HPO, slower

model:
  n_estimators: 200
  max_depth: 5
  learning_rate: 0.1
```

---

## 🧠 Design Decisions

| Decision | Rationale |
|----------|-----------|
| XGBoost over LightGBM | Slightly better AUC on tabular fraud data; both work |
| `scale_pos_weight` over SMOTE | Faster, no synthetic samples, works well with XGBoost |
| PR-AUC as primary HPO metric | More informative than ROC-AUC for imbalanced classes |
| Threshold tuning | Default 0.5 is rarely optimal; F1-optimal threshold found via PR curve |
| TreeExplainer (SHAP) | Exact, fast for tree models; no approximation needed |
| Stratified splits | Preserves the ~2% fraud rate in both train and test |

---

## 📦 Tech Stack

- **ML**: XGBoost, scikit-learn, imbalanced-learn
- **Explainability**: SHAP
- **MLOps**: MLflow (tracking), DVC (versioning)
- **API**: FastAPI + Uvicorn + Pydantic
- **CI/CD**: GitHub Actions
- **Logging**: Loguru
- **Testing**: pytest
