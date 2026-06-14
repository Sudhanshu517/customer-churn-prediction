"""
feature_engineering.py
======================
Feature engineering pipeline for the Customer Churn Prediction System.

Creates only features that are valid at inference time
(no leakage from the target variable).

New Features
------------
  AvgMonthlySpend      : TotalCharges / (tenure + epsilon)
  ContractLengthScore  : Ordinal score from contract type
  ServiceCount         : Number of active add-on services
  HasOnlineServices    : Binary — any online service active?
  HasSecurityServices  : Binary — security/backup/support active?
  PaymentRiskScore     : Composite risk from payment method + contract
"""

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Service columns that will exist in the raw (pre-encoded) DataFrame
ONLINE_SERVICE_COLS: List[str] = [
    "OnlineSecurity", "OnlineBackup", "StreamingTV", "StreamingMovies",
]

SECURITY_SERVICE_COLS: List[str] = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
]

ALL_SERVICE_COLS: List[str] = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "MultipleLines",
]

# Contract risk mapping (longer contract -> lower risk)
CONTRACT_SCORE_MAP: dict = {
    "Month-to-month": 1,
    "One year": 2,
    "Two year": 3,
}

# Payment risk mapping (electronic / manual -> higher risk of churn)
PAYMENT_RISK_MAP: dict = {
    "Electronic check": 4,
    "Mailed check": 3,
    "Bank transfer (automatic)": 2,
    "Credit card (automatic)": 1,
}


# ─────────────────────────────────────────────────────────────────────────────
# Individual Feature Creators
# ─────────────────────────────────────────────────────────────────────────────

def avg_monthly_spend(df: pd.DataFrame) -> pd.Series:
    """
    AvgMonthlySpend = TotalCharges / (tenure + 1e-6)

    Captures actual spending rate per month, more informative than
    TotalCharges alone for short-tenure customers.
    """
    return df["TotalCharges"] / (df["tenure"] + 1e-6)


def contract_length_score(df: pd.DataFrame) -> pd.Series:
    """
    ContractLengthScore — ordinal encoding of Contract type.

    Month-to-month = 1 (highest churn risk)
    One year       = 2
    Two year       = 3 (lowest churn risk)
    """
    if "Contract" in df.columns:
        return df["Contract"].map(CONTRACT_SCORE_MAP).fillna(1).astype(int)
    # If already one-hot encoded, reconstruct
    score = pd.Series(np.ones(len(df), dtype=int), index=df.index)
    if "Contract_One year" in df.columns:
        score = np.where(df["Contract_One year"] == 1, 2, score)
    if "Contract_Two year" in df.columns:
        score = np.where(df["Contract_Two year"] == 1, 3, score)
    return pd.Series(score, index=df.index)


def service_count(df: pd.DataFrame) -> pd.Series:
    """
    ServiceCount — total number of add-on services the customer uses.

    Counts across: OnlineSecurity, OnlineBackup, DeviceProtection,
    TechSupport, StreamingTV, StreamingMovies, MultipleLines.
    'Yes' maps to 1, anything else to 0.
    """
    count = pd.Series(np.zeros(len(df), dtype=int), index=df.index)
    for col in ALL_SERVICE_COLS:
        if col in df.columns:
            count += (df[col] == "Yes").astype(int)
    return count


def has_online_services(df: pd.DataFrame) -> pd.Series:
    """
    HasOnlineServices — 1 if any online streaming or backup service is active.
    """
    flag = pd.Series(np.zeros(len(df), dtype=int), index=df.index)
    for col in ONLINE_SERVICE_COLS:
        if col in df.columns:
            flag = np.maximum(flag, (df[col] == "Yes").astype(int))
    return pd.Series(flag, index=df.index)


def has_security_services(df: pd.DataFrame) -> pd.Series:
    """
    HasSecurityServices — 1 if any security/protection service is active.
    """
    flag = pd.Series(np.zeros(len(df), dtype=int), index=df.index)
    for col in SECURITY_SERVICE_COLS:
        if col in df.columns:
            flag = np.maximum(flag, (df[col] == "Yes").astype(int))
    return pd.Series(flag, index=df.index)


def payment_risk_score(df: pd.DataFrame) -> pd.Series:
    """
    PaymentRiskScore — composite score combining:
      - Payment method risk (1-4, higher = riskier)
      - Contract inverse score (inverted: month-to-month = 3, two year = 1)

    Formula: payment_risk + (4 - contract_score)
    Range: 2-7  (higher = more likely to churn based on business intuition)
    """
    # Payment risk component
    if "PaymentMethod" in df.columns:
        pay_risk = df["PaymentMethod"].map(PAYMENT_RISK_MAP).fillna(2)
    else:
        # Reconstruct from OHE columns
        pay_risk = pd.Series(np.full(len(df), 2.0), index=df.index)
        if "PaymentMethod_Electronic check" in df.columns:
            pay_risk = np.where(df["PaymentMethod_Electronic check"] == 1, 4, pay_risk)
        if "PaymentMethod_Mailed check" in df.columns:
            pay_risk = np.where(df["PaymentMethod_Mailed check"] == 1, 3, pay_risk)
        if "PaymentMethod_Credit card (automatic)" in df.columns:
            pay_risk = np.where(df["PaymentMethod_Credit card (automatic)"] == 1, 1, pay_risk)
        pay_risk = pd.Series(pay_risk, index=df.index)

    # Contract inverse component
    contract_score_val = contract_length_score(df)
    inverse_contract = 4 - contract_score_val  # month-to-month=3, two year=1

    return (pay_risk + inverse_contract).astype(float)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature engineering transformations.

    Must be called BEFORE one-hot encoding so that raw string
    columns (Contract, PaymentMethod, etc.) are still available.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or missing-value-handled DataFrame (pre-OHE).

    Returns
    -------
    pd.DataFrame
        DataFrame with 6 new engineered columns appended.
    """
    df = df.copy()

    df["AvgMonthlySpend"]     = avg_monthly_spend(df)
    df["ContractLengthScore"] = contract_length_score(df)
    df["ServiceCount"]        = service_count(df)
    df["HasOnlineServices"]   = has_online_services(df)
    df["HasSecurityServices"] = has_security_services(df)
    df["PaymentRiskScore"]    = payment_risk_score(df)

    new_features = [
        "AvgMonthlySpend", "ContractLengthScore", "ServiceCount",
        "HasOnlineServices", "HasSecurityServices", "PaymentRiskScore",
    ]
    logger.info(f"Feature engineering complete OK  |  Added: {new_features}")
    return df

