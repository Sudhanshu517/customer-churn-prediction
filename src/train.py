"""
train.py
========
Model training pipeline for the Customer Churn Prediction System.

Features:
  - Class imbalance handling (class_weight='balanced', optional SMOTE)
  - Stratified train/test split
  - RandomizedSearchCV hyperparameter tuning for all 3 models
  - Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC
  - Saves: best_model.pkl, model_comparison.csv, final_metrics.json
"""

import os
import json
import logging
import warnings
from typing import Tuple, Dict, Any, Optional

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
MODEL_DIR = "outputs/models"
BEST_MODEL_PATH = f"{MODEL_DIR}/best_model.pkl"
COMPARISON_CSV_PATH = f"{MODEL_DIR}/model_comparison.csv"
FINAL_METRICS_PATH = f"{MODEL_DIR}/final_metrics.json"

# â”€â”€ Hyperparameter Search Spaces â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
LR_PARAM_DIST: Dict[str, Any] = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear"],
    "max_iter": [500],
}

RF_PARAM_DIST: Dict[str, Any] = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}

XGB_PARAM_DIST: Dict[str, Any] = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 4, 5, 6, 7],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5],
    "gamma": [0, 0.1, 0.2, 0.3],
}


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 1. Data Splitting
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def split_data(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Stratified train/test split to preserve class distribution.

    Parameters
    ----------
    df          : pd.DataFrame  fully preprocessed DataFrame
    target_col  : str           target column name
    test_size   : float         fraction for test set
    random_state: int

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Log class distribution
    churn_rate = y.mean() * 100
    logger.info(f"Class distribution â€” Churn: {y.sum()} ({churn_rate:.1f}%)  "
                f"No Churn: {(~y.astype(bool)).sum()} ({100 - churn_rate:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 2. Optional SMOTE
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply SMOTE oversampling to training data only.

    Parameters
    ----------
    X_train, y_train : training features and labels

    Returns
    -------
    X_resampled, y_resampled : numpy arrays
    """
    try:
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=random_state, k_neighbors=5)
        X_res, y_res = smote.fit_resample(X_train, y_train)
        logger.info(f"SMOTE applied â€” new training size: {len(X_res)} "
                    f"(Churn: {y_res.sum()}, No Churn: {(~y_res.astype(bool)).sum()})")
        return X_res, y_res
    except ImportError:
        logger.warning("imbalanced-learn not installed. Skipping SMOTE.")
        return X_train.values, y_train.values


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 3. Metrics Computation
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_metrics(
    model: Any,
    X_test: Any,
    y_test: Any,
    model_name: str = "Model",
) -> Dict[str, float]:
    """
    Compute all evaluation metrics for a trained model.

    Returns
    -------
    dict with keys: Accuracy, Precision, Recall, F1, ROC_AUC, PR_AUC
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC_AUC":   round(roc_auc_score(y_test, y_prob), 4),
        "PR_AUC":    round(average_precision_score(y_test, y_prob), 4),
    }

    logger.info(
        f"{model_name:30s}  "
        f"Acc={metrics['Accuracy']:.4f}  "
        f"F1={metrics['F1']:.4f}  "
        f"ROC-AUC={metrics['ROC_AUC']:.4f}  "
        f"PR-AUC={metrics['PR_AUC']:.4f}"
    )
    return metrics


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 4. Individual Model Trainers
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train_logistic_regression(
    X_train: Any,
    y_train: Any,
    n_iter: int = 20,
    cv: int = 5,
    random_state: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train Logistic Regression with RandomizedSearchCV.
    Uses class_weight='balanced' to handle imbalance.
    """
    logger.info("Training Logistic Regression with RandomizedSearchCV â€¦")
    base_model = LogisticRegression(class_weight="balanced", random_state=random_state)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=LR_PARAM_DIST,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        scoring="roc_auc",
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    logger.info(f"LR best params: {search.best_params_}  CV ROC-AUC: {search.best_score_:.4f}")
    return best, {"best_params": search.best_params_, "cv_score": round(search.best_score_, 4)}


def train_random_forest(
    X_train: Any,
    y_train: Any,
    n_iter: int = 20,
    cv: int = 5,
    random_state: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train Random Forest with RandomizedSearchCV.
    Uses class_weight='balanced' to handle imbalance.
    """
    logger.info("Training Random Forest with RandomizedSearchCV â€¦")
    base_model = RandomForestClassifier(class_weight="balanced", random_state=random_state, n_jobs=-1)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=RF_PARAM_DIST,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        scoring="roc_auc",
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    logger.info(f"RF best params: {search.best_params_}  CV ROC-AUC: {search.best_score_:.4f}")
    return best, {"best_params": search.best_params_, "cv_score": round(search.best_score_, 4)}


def train_xgboost(
    X_train: Any,
    y_train: Any,
    n_iter: int = 20,
    cv: int = 5,
    random_state: int = 42,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train XGBoost with RandomizedSearchCV.
    Uses scale_pos_weight to handle imbalance.
    """
    logger.info("Training XGBoost with RandomizedSearchCV â€¦")
    neg = int((np.array(y_train) == 0).sum())
    pos = int((np.array(y_train) == 1).sum())
    scale_pos_weight = neg / pos if pos > 0 else 1.0

    base_model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
        eval_metric="logloss",
        verbosity=0,
        use_label_encoder=False,
    )
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=XGB_PARAM_DIST,
        n_iter=n_iter,
        cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state),
        scoring="roc_auc",
        n_jobs=-1,
        random_state=random_state,
        verbose=0,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    logger.info(f"XGB best params: {search.best_params_}  CV ROC-AUC: {search.best_score_:.4f}")
    return best, {"best_params": search.best_params_, "cv_score": round(search.best_score_, 4)}


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 5. Full Training Orchestrator
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def train_all_models(
    df: pd.DataFrame,
    target_col: str = "Churn",
    use_smote: bool = False,
    n_iter: int = 20,
    cv: int = 5,
    random_state: int = 42,
) -> Tuple[Any, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """
    Full training pipeline: split â†’ (optional SMOTE) â†’ tune â†’ evaluate â†’ save.

    Parameters
    ----------
    df          : pd.DataFrame  fully preprocessed + feature-engineered DataFrame
    target_col  : str
    use_smote   : bool          apply SMOTE to training data
    n_iter      : int           RandomizedSearchCV iterations
    cv          : int           cross-validation folds
    random_state: int

    Returns
    -------
    best_model      : trained sklearn/xgb model
    comparison_df   : pd.DataFrame of all model metrics
    trained_models  : dict of all trained model objects
    tuning_results  : dict of best params + CV scores per model
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # â”€â”€ Split â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    X_train, X_test, y_train, y_test = split_data(df, target_col, random_state=random_state)

    # Keep X_test as DataFrame for SHAP compatibility
    X_test_df = X_test.copy()

    # â”€â”€ Optional SMOTE â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if use_smote:
        X_train_arr, y_train_arr = apply_smote(X_train, y_train, random_state)
        X_train_input = X_train_arr
        y_train_input = y_train_arr
    else:
        X_train_input = X_train
        y_train_input = y_train

    # â”€â”€ Train all models â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    trained_models: Dict[str, Any] = {}
    tuning_results: Dict[str, Any] = {}
    metrics_list = []

    # Logistic Regression
    lr_model, lr_tuning = train_logistic_regression(X_train_input, y_train_input, n_iter, cv, random_state)
    trained_models["Logistic Regression"] = lr_model
    tuning_results["Logistic Regression"] = lr_tuning
    lr_metrics = compute_metrics(lr_model, X_test_df, y_test, "Logistic Regression")
    lr_metrics["Best_Params"] = str(lr_tuning["best_params"])
    lr_metrics["CV_ROC_AUC"] = lr_tuning["cv_score"]
    metrics_list.append(lr_metrics)

    # Random Forest
    rf_model, rf_tuning = train_random_forest(X_train_input, y_train_input, n_iter, cv, random_state)
    trained_models["Random Forest"] = rf_model
    tuning_results["Random Forest"] = rf_tuning
    rf_metrics = compute_metrics(rf_model, X_test_df, y_test, "Random Forest")
    rf_metrics["Best_Params"] = str(rf_tuning["best_params"])
    rf_metrics["CV_ROC_AUC"] = rf_tuning["cv_score"]
    metrics_list.append(rf_metrics)

    # XGBoost
    xgb_model, xgb_tuning = train_xgboost(X_train_input, y_train_input, n_iter, cv, random_state)
    trained_models["XGBoost"] = xgb_model
    tuning_results["XGBoost"] = xgb_tuning
    xgb_metrics = compute_metrics(xgb_model, X_test_df, y_test, "XGBoost")
    xgb_metrics["Best_Params"] = str(xgb_tuning["best_params"])
    xgb_metrics["CV_ROC_AUC"] = xgb_tuning["cv_score"]
    metrics_list.append(xgb_metrics)

    # â”€â”€ Build comparison DataFrame â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    comparison_df = pd.DataFrame(metrics_list).set_index("Model")
    comparison_df.to_csv(COMPARISON_CSV_PATH)
    logger.info(f"Model comparison saved â†’ {COMPARISON_CSV_PATH}")

    # â”€â”€ Select best model (ROC-AUC + F1 composite) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    comparison_df["composite_score"] = (
        0.6 * comparison_df["ROC_AUC"] + 0.4 * comparison_df["F1"]
    )
    best_model_name = comparison_df["composite_score"].idxmax()
    best_model = trained_models[best_model_name]
    best_row = comparison_df.loc[best_model_name]

    logger.info(f"\n{'='*60}")
    logger.info(f"  Best Model: {best_model_name}")
    logger.info(f"  ROC-AUC:   {best_row['ROC_AUC']:.4f}")
    logger.info(f"  F1 Score:  {best_row['F1']:.4f}")
    logger.info(f"  PR-AUC:    {best_row['PR_AUC']:.4f}")
    logger.info(f"{'='*60}\n")

    # â”€â”€ Save best model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    model_artifact = {
        "model": best_model,
        "model_name": best_model_name,
        "feature_names": list(X_train.columns),
        "all_models": trained_models,
    }
    joblib.dump(model_artifact, BEST_MODEL_PATH)
    logger.info(f"Best model saved â†’ {BEST_MODEL_PATH}")

    # â”€â”€ Save final_metrics.json â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Get top features for resume bullet points
    top_features = _get_top_features(best_model, list(X_train.columns))

    final_metrics = {
        "best_model": best_model_name,
        "roc_auc": float(best_row["ROC_AUC"]),
        "pr_auc": float(best_row["PR_AUC"]),
        "f1_score": float(best_row["F1"]),
        "accuracy": float(best_row["Accuracy"]),
        "precision": float(best_row["Precision"]),
        "recall": float(best_row["Recall"]),
        "cv_roc_auc": float(best_row["CV_ROC_AUC"]),
        "top_features": top_features,
        "dataset_size": len(df),
        "n_features": len(X_train.columns),
        "smote_used": use_smote,
    }
    with open(FINAL_METRICS_PATH, "w") as f:
        json.dump(final_metrics, f, indent=2)
    logger.info(f"Final metrics saved â†’ {FINAL_METRICS_PATH}")

    return best_model, comparison_df, trained_models, tuning_results


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 6. Utility: Feature Importance Extraction
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _get_top_features(model: Any, feature_names: list, top_n: int = 10) -> list:
    """Extract top N feature names from a trained model."""
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            return feature_names[:top_n]

        indices = np.argsort(importances)[::-1][:top_n]
        return [feature_names[i] for i in indices]
    except Exception:
        return feature_names[:top_n]


