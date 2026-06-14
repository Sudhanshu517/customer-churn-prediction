# 📡 Customer Churn Prediction System

> **Amazon Summer ML School Portfolio Project**  
> End-to-end classical ML pipeline for predicting telecom customer churn with SHAP explainability and business impact analysis.

---

## 📋 Problem Statement

Customer churn — the decision by a customer to stop using a service — is one of the most costly problems in subscription businesses. Research shows that **acquiring a new customer costs 5–25× more** than retaining an existing one. Early identification of at-risk customers allows targeted retention campaigns, significantly improving revenue retention.

**Goal:** Build a production-ready ML system that predicts whether a telecom customer will churn, providing:
- Binary churn classification
- Churn probability (0–1)
- Risk tier (Low / Medium / High)
- SHAP-based explanation per prediction

---

## 📦 Dataset Description

**IBM Telco Customer Churn Dataset** — 7,043 customers, 21 features

| Feature Group | Features |
|--------------|---------|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, PaperlessBilling, PaymentMethod |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Charges | MonthlyCharges, TotalCharges |
| Target | **Churn** (Yes / No) |

**Class Distribution:** ~26.5% Churn (imbalanced — addressed via `class_weight='balanced'` and optional SMOTE)

**Data Source:** [Kaggle — IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## 🔧 Feature Engineering

6 derived features created from existing columns (no target leakage):

| Feature | Formula | Business Intuition |
|---------|---------|-------------------|
| `AvgMonthlySpend` | TotalCharges / (tenure + ε) | True spending rate per month |
| `ContractLengthScore` | Month-to-month=1, 1yr=2, 2yr=3 | Customer commitment level |
| `ServiceCount` | Count of active add-on services | Engagement depth with platform |
| `HasOnlineServices` | 1 if any streaming/backup active | Digital adoption indicator |
| `HasSecurityServices` | 1 if any security service active | Security awareness proxy |
| `PaymentRiskScore` | PaymentRisk + (4 - ContractScore) | Composite behavioral risk signal |

---

## 🤖 Model Comparison

All models tuned with **RandomizedSearchCV** (20 iterations, 5-fold stratified CV).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|-------|----------|-----------|--------|----|---------|--------|
| Logistic Regression | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — |
| XGBoost | — | — | — | — | — | — |

> *Metrics populated after running `python run_pipeline.py`*

**Selection Criterion:** Composite Score = `0.6 × ROC-AUC + 0.4 × F1`  
**PR-AUC** is prioritized for imbalanced classification over Accuracy.

---

## ⚖️ Imbalance Handling Strategy

| Strategy | Applied To |
|---------|-----------|
| `class_weight='balanced'` | Logistic Regression, Random Forest |
| `scale_pos_weight` (neg/pos ratio) | XGBoost |
| **SMOTE** (optional, training-only) | All models via `--no-smote` flag |
| Stratified train/test split | All experiments |

---

## 🚀 Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Add Dataset
Place `telco_customer_churn.csv` in the `data/` directory.

### 3. Run Full Pipeline
```bash
python run_pipeline.py
```

### 4. Optional Flags
```bash
python run_pipeline.py --skip-eda        # Skip EDA plots (faster)
python run_pipeline.py --no-smote        # Disable SMOTE
python run_pipeline.py --n-iter 10       # Faster tuning (fewer iterations)
python run_pipeline.py --model-only      # Train only, skip evaluation
```

### 5. Launch Dashboard
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
customer-churn-prediction/
│
├── data/
│   └── telco_customer_churn.csv       ← Place dataset here
├── outputs/
│   ├── plots/                         ← All generated plots
│   └── models/
│       ├── best_model.pkl             ← Best trained model
│       ├── scaler.pkl                 ← Fitted StandardScaler
│       ├── model_comparison.csv       ← All model metrics
│       └── final_metrics.json         ← Resume-ready metrics
├── src/
│   ├── __init__.py
│   ├── preprocess.py                  ← Data cleaning pipeline
│   ├── feature_engineering.py        ← 6 derived features
│   ├── train.py                       ← Model training + tuning
│   ├── evaluate.py                    ← EDA + evaluation + SHAP
│   └── predict.py                     ← Inference + SHAP explanation
├── app.py                             ← Streamlit dashboard (7 tabs)
├── run_pipeline.py                    ← CLI entry point
├── requirements.txt
├── README.md
└── report.md
```

---

## 📊 Generated Outputs

### EDA Plots
| Plot | Description |
|------|-------------|
| `churn_distribution.png` | Class balance visualization |
| `correlation_heatmap.png` | Feature correlation matrix |
| `churn_by_contract.png` | Churn rate by contract type |
| `churn_by_payment_method.png` | Churn rate by payment method |
| `tenure_vs_churn.png` | Tenure distribution vs churn |
| `monthly_charges_vs_churn.png` | Charges vs churn analysis |

### Model & Explainability
| Plot | Description |
|------|-------------|
| `roc_curve_comparison.png` | ROC overlay for all 3 models |
| `pr_curve_comparison.png` | Precision-Recall overlay |
| `confusion_matrix_*.png` | Per-model confusion matrices |
| `feature_importance.png` | Top 20 model-native importances |
| `shap_summary.png` | Global SHAP beeswarm plot |

### Business Impact
| Plot | Description |
|------|-------------|
| `revenue_at_risk.png` | Monthly + Annual revenue at risk |
| `churn_risk_distribution.png` | Customer risk tier segmentation |

---

## 🔭 Future Improvements

1. **Calibrated Probabilities** — Platt scaling or isotonic regression for better-calibrated outputs
2. **Threshold Optimization** — Cost-sensitive threshold tuning (churn miss cost > false alarm cost)
3. **Temporal Features** — Rolling averages of charges over time windows
4. **Survival Analysis** — Time-to-churn modeling with Cox Proportional Hazards
5. **Model Monitoring** — Data drift detection + model retraining triggers
6. **A/B Testing** — Measure retention campaign lift using predicted churn scores
7. **API Deployment** — FastAPI wrapper around `predict_single()` for production serving

---

## 📜 License

MIT License — for educational and portfolio use.
