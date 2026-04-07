"""
model_training.py
-----------------
Trains an XGBoost classifier with:
- Class imbalance handling via scale_pos_weight (or optional SMOTE)
- Basic hyperparameter tuning via RandomizedSearchCV
- MLflow experiment tracking
- Model saved to disk
"""

import numpy as np
import joblib
import mlflow
import mlflow.xgboost
from pathlib import Path
from loguru import logger
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from imblearn.over_sampling import SMOTE


MODEL_PATH = Path("models/fraud_detector.joblib")
MLFLOW_EXPERIMENT = "fraud-detection"


def compute_scale_pos_weight(y_train: np.ndarray) -> float:
    """
    XGBoost's built-in class weight balancing.
    scale_pos_weight = count(negative) / count(positive)
    """
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    weight = n_neg / n_pos
    logger.info(f"scale_pos_weight = {weight:.2f} (neg={n_neg:,}, pos={n_pos:,})")
    return weight


def apply_smote(X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42):
    """
    Optional: oversample the minority class using SMOTE.
    Use this instead of scale_pos_weight for very severe imbalance.
    """
    logger.info("Applying SMOTE oversampling...")
    sm = SMOTE(random_state=random_state)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE: {X_res.shape[0]:,} samples | fraud rate: {y_res.mean():.2%}")
    return X_res, y_res


def get_param_grid() -> dict:
    """
    Hyperparameter search space for RandomizedSearchCV.
    Kept small for fast tuning (1-2 min).
    """
    return {
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "n_estimators": [100, 200, 300],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    }


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list,
    use_smote: bool = False,
    n_iter: int = 10,
    random_state: int = 42,
) -> XGBClassifier:
    """
    Train XGBoost with hyperparameter tuning.
    Logs all params + metrics to MLflow.
    Returns the best fitted model.
    """
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Handle class imbalance
    if use_smote:
        X_train, y_train = apply_smote(X_train, y_train, random_state)
        scale_pos_weight = 1  # SMOTE already balanced the classes
    else:
        scale_pos_weight = compute_scale_pos_weight(y_train)

    # Base model — scale_pos_weight handles imbalance natively
    base_model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="aucpr",        # PR-AUC is better than ROC-AUC for imbalanced data
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
    )

    # Stratified k-fold to keep fraud ratio in each fold
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=get_param_grid(),
        n_iter=n_iter,
        scoring="roc_auc",          # Optimize for AUC during search
        cv=cv,
        n_jobs=-1,
        random_state=random_state,
        verbose=1,
    )

    # --- MLflow tracking ---
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    with mlflow.start_run(run_name="xgboost-tuned"):
        logger.info(f"Starting hyperparameter search ({n_iter} iterations)...")
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        best_params = search.best_params_
        best_cv_score = search.best_score_

        logger.info(f"Best CV AUC: {best_cv_score:.4f}")
        logger.info(f"Best params: {best_params}")

        # Log to MLflow
        mlflow.log_params(best_params)
        mlflow.log_metric("cv_roc_auc", best_cv_score)
        mlflow.log_param("use_smote", use_smote)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)
        mlflow.xgboost.log_model(best_model, artifact_path="model")

        # Save model locally
        joblib.dump(best_model, MODEL_PATH)
        logger.info(f"Model saved to {MODEL_PATH}")

    return best_model
