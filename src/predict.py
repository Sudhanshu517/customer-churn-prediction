"""
predict.py
==========
Inference module for the Customer Churn Prediction System.

Supports:
  - Single customer prediction (with SHAP explanation)
  - Batch CSV inference
  - Risk level categorization: Low / Medium / High
"""

import os
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)

BEST_MODEL_PATH = "outputs/models/best_model.pkl"
SCALER_PATH = "outputs/models/scaler.pkl"

# Numerical columns that need to be scaled at inference time
NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 1. Artifact Loading
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_artifacts(
    model_path: str = BEST_MODEL_PATH,
    scaler_path: str = SCALER_PATH,
) -> Tuple[Any, Any, str, List[str]]:
    """
    Load trained model, scaler, model name, and feature list.

    Returns
    -------
    model        : trained sklearn/xgb model
    scaler       : fitted StandardScaler
    model_name   : str
    feature_names: list of feature column names
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Please run the training pipeline first: python run_pipeline.py"
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Scaler not found at {scaler_path}. "
            "Please run the training pipeline first: python run_pipeline.py"
        )

    artifact = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    model = artifact["model"]
    model_name = artifact["model_name"]
    feature_names = artifact["feature_names"]

    logger.info(f"Loaded model: {model_name} | Features: {len(feature_names)}")
    return model, scaler, model_name, feature_names


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 2. Risk Level Mapping
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def get_risk_level(probability: float) -> str:
    """
    Map churn probability to risk tier.

    Thresholds:
      < 0.33  â†’ Low
      < 0.66  â†’ Medium
      >= 0.66 â†’ High
    """
    if probability < 0.33:
        return "Low"
    elif probability < 0.66:
        return "Medium"
    else:
        return "High"


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 3. Feature Preparation
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _prepare_input(
    customer_data: Dict[str, Any],
    scaler: Any,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Transform raw customer dict into a model-ready DataFrame row.

    Steps:
      1. Feature engineering (matching training pipeline)
      2. One-hot encode categoricals
      3. Scale numericals
      4. Align to training feature columns (fill missing with 0)

    Parameters
    ----------
    customer_data : dict  raw customer attributes (matching IBM Telco schema)
    scaler        : StandardScaler fitted on training data
    feature_names : list  columns the model expects

    Returns
    -------
    pd.DataFrame  â€” single row aligned to training features
    """
    # Import feature engineering locally to avoid circular imports
    from src.feature_engineering import engineer_features
    from src.preprocess import CATEGORICAL_FEATURES, NUMERICAL_FEATURES as NUM_FEATS

    df = pd.DataFrame([customer_data])

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # Drop customerID if present
    df = df.drop(columns=["customerID"], errors="ignore")
    df = df.drop(columns=["Churn"], errors="ignore")

    # Apply feature engineering
    df = engineer_features(df)

    # One-hot encode
    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols_present, drop_first=True, dtype=int)

    # Scale numericals
    num_cols_present = [c for c in NUM_FEATS if c in df.columns]
    if num_cols_present:
        df[num_cols_present] = scaler.transform(df[num_cols_present])

    # Align columns to training feature set
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0
    df = df[feature_names]

    return df


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 4. Single Prediction
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def predict_single(
    customer_data: Dict[str, Any],
    model: Any,
    scaler: Any,
    feature_names: List[str],
) -> Dict[str, Any]:
    """
    Predict churn probability for a single customer.

    Parameters
    ----------
    customer_data : dict   raw customer attributes
    model         : trained model
    scaler        : fitted StandardScaler
    feature_names : list

    Returns
    -------
    dict with keys:
      churn_probability : float  (0â€“1)
      churn_prediction  : int    (0 or 1)
      risk_level        : str    (Low / Medium / High)
    """
    X = _prepare_input(customer_data, scaler, feature_names)
    prob = float(model.predict_proba(X)[0, 1])
    pred = int(model.predict(X)[0])
    risk = get_risk_level(prob)

    result = {
        "churn_probability": round(prob, 4),
        "churn_prediction": pred,
        "churn_label": "Will Churn" if pred == 1 else "Will Not Churn",
        "risk_level": risk,
    }
    logger.info(f"Prediction: {result['churn_label']} | Prob: {prob:.4f} | Risk: {risk}")
    return result


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 5. SHAP Single-Prediction Explanation
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def explain_single(
    customer_data: Dict[str, Any],
    model: Any,
    model_name: str,
    scaler: Any,
    feature_names: List[str],
    top_n: int = 10,
) -> Optional[Dict[str, Any]]:
    """
    Compute SHAP values for a single customer prediction.

    Returns
    -------
    dict with:
      feature_names   : list
      shap_values     : list  (contribution per feature)
      base_value      : float (expected model output)
      predicted_value : float (final output)
    Returns None if SHAP is not available.
    """
    try:
        import shap

        X = _prepare_input(customer_data, scaler, feature_names)

        if model_name in ["Random Forest", "XGBoost"]:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            base_val = float(explainer.expected_value[1]) if isinstance(
                explainer.expected_value, (list, np.ndarray)
            ) else float(explainer.expected_value)
        else:
            explainer = shap.LinearExplainer(model, X)
            shap_vals = explainer.shap_values(X)
            base_val = float(explainer.expected_value)

        shap_row = shap_vals[0]
        sorted_idx = np.argsort(np.abs(shap_row))[::-1][:top_n]

        return {
            "feature_names": [feature_names[i] for i in sorted_idx],
            "shap_values": [float(shap_row[i]) for i in sorted_idx],
            "base_value": base_val,
            "predicted_value": float(model.predict_proba(X)[0, 1]),
        }
    except ImportError:
        logger.warning("SHAP not installed â€” explanation unavailable.")
        return None
    except Exception as e:
        logger.error(f"SHAP explanation failed: {e}")
        return None


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 6. Batch Prediction
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def predict_batch(
    input_csv: str,
    output_csv: str,
    model: Any,
    scaler: Any,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Run batch predictions on a CSV file.

    Parameters
    ----------
    input_csv     : str  path to input CSV (IBM Telco schema)
    output_csv    : str  where to save results
    model         : trained model
    scaler        : fitted StandardScaler
    feature_names : list

    Returns
    -------
    pd.DataFrame  â€” original data with 3 new columns:
      churn_probability, churn_prediction, risk_level
    """
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df_input = pd.read_csv(input_csv)
    logger.info(f"Batch inference: {len(df_input)} rows from {input_csv}")

    # Import feature engineering
    from src.feature_engineering import engineer_features
    from src.preprocess import CATEGORICAL_FEATURES, NUMERICAL_FEATURES as NUM_FEATS

    df_proc = df_input.copy()
    df_proc["TotalCharges"] = pd.to_numeric(df_proc["TotalCharges"], errors="coerce").fillna(0.0)
    df_proc = df_proc.drop(columns=["customerID", "Churn"], errors="ignore")
    df_proc = engineer_features(df_proc)

    cat_cols_present = [c for c in CATEGORICAL_FEATURES if c in df_proc.columns]
    df_proc = pd.get_dummies(df_proc, columns=cat_cols_present, drop_first=True, dtype=int)

    num_cols_present = [c for c in NUM_FEATS if c in df_proc.columns]
    if num_cols_present:
        df_proc[num_cols_present] = scaler.transform(df_proc[num_cols_present])

    for col in feature_names:
        if col not in df_proc.columns:
            df_proc[col] = 0
    df_proc = df_proc[feature_names]

    probs = model.predict_proba(df_proc)[:, 1]
    preds = model.predict(df_proc)
    risks = [get_risk_level(p) for p in probs]

    df_input["churn_probability"] = probs.round(4)
    df_input["churn_prediction"] = preds
    df_input["risk_level"] = risks

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_input.to_csv(output_csv, index=False)
    logger.info(f"Batch predictions saved â†’ {output_csv}")

    return df_input


