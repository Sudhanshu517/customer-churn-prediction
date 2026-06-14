# 📑 Technical Report — Customer Churn Prediction System

**Amazon Summer ML School Portfolio Project**  
Author: [Your Name] | Dataset: IBM Telco Customer Churn | Language: Python 3.10+

---

## 1. Architecture Overview

```mermaid
flowchart TD
    A[📥 Raw CSV Data\nIBM Telco 7043 rows] --> B[preprocess.py\nClean + Encode + Scale]
    B --> C[feature_engineering.py\n6 Derived Features]
    C --> D{EDA Plots\n6 Visualizations}
    C --> E[train.py\nRandomizedSearchCV]
    E --> F[Logistic Regression\nclass_weight=balanced]
    E --> G[Random Forest\nclass_weight=balanced]
    E --> H[XGBoost\nscale_pos_weight]
    F --> I[evaluate.py\nMetrics + SHAP]
    G --> I
    H --> I
    I --> J[🏆 Best Model\nbest_model.pkl]
    J --> K[📊 Streamlit Dashboard\n7 Tabs]
    I --> L[📈 Business Impact\nRevenue at Risk]
    J --> M[🔮 Churn Predictor\n+ SHAP Explanation]
```

---

## 2. Training Pipeline

### 2.1 Data Preprocessing

| Step | Method | Detail |
|------|--------|--------|
| Missing values | Median/Mode imputation | TotalCharges: numeric coercion → median fill |
| Duplicates | exact-row dedup | `drop_duplicates()` |
| Outliers | IQR capping | Lower = Q1-1.5×IQR, Upper = Q3+1.5×IQR |
| Target encoding | Binary map | Yes→1, No→0 |
| Categorical encoding | One-hot (drop_first=True) | Avoids multicollinearity |
| Numerical scaling | StandardScaler | Fit on train only; saved as `scaler.pkl` |

### 2.2 Feature Engineering

All 6 features derived from pre-existing columns — **zero target leakage**:

```python
AvgMonthlySpend     = TotalCharges / (tenure + 1e-6)
ContractLengthScore = {Month-to-month:1, One year:2, Two year:3}
ServiceCount        = Σ active services (OnlineSecurity, Backup, TV, Movies, ...)
HasOnlineServices   = 1 if any streaming/backup active
HasSecurityServices = 1 if any security/protection active
PaymentRiskScore    = payment_risk_score + (4 - contract_score)
```

### 2.3 Class Imbalance Handling

The IBM Telco dataset has **~26.5% churn** (minority class).

| Strategy | Implementation |
|---------|---------------|
| `class_weight='balanced'` | Logistic Regression, Random Forest |
| `scale_pos_weight = neg/pos` | XGBoost |
| Stratified split | `train_test_split(..., stratify=y)` |
| SMOTE (optional) | `imblearn.over_sampling.SMOTE` — training data only |

### 2.4 Hyperparameter Tuning

**Method:** RandomizedSearchCV with StratifiedKFold (5-fold), scoring = ROC-AUC

| Model | Search Space |
|-------|-------------|
| Logistic Regression | C ∈ {0.001→100}, penalty ∈ {l1, l2} |
| Random Forest | n_estimators, max_depth, min_samples_split, max_features |
| XGBoost | n_estimators, learning_rate, max_depth, subsample, colsample_bytree, gamma |

---

## 3. Evaluation Metrics

> **Why PR-AUC?**  
> For imbalanced classification, PR-AUC is more informative than ROC-AUC because it focuses on the minority class (churners). A model with high ROC-AUC can still be poor at identifying actual churners if precision is low.

| Metric | Formula | Why Used |
|--------|---------|---------|
| Accuracy | (TP+TN) / N | Baseline measure |
| Precision | TP / (TP+FP) | Cost of false alarms |
| Recall | TP / (TP+FN) | Cost of missing churners |
| F1 Score | 2 × P×R / (P+R) | Harmonic balance |
| ROC-AUC | Area under ROC | Overall discrimination |
| **PR-AUC** | Area under PR curve | **Primary metric for imbalance** |

### 3.1 Model Performance Table

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | CV-AUC |
|-------|----------|-----------|--------|----|---------|--------|--------|
| Logistic Regression | — | — | — | — | — | — | — |
| Random Forest | — | — | — | — | — | — | — |
| XGBoost | — | — | — | — | — | — | — |

> *Populated after running `python run_pipeline.py`*

**Model Selection Formula:**  
`Composite Score = 0.6 × ROC-AUC + 0.4 × F1`

---

## 4. Explainability Results

### 4.1 SHAP (SHapley Additive exPlanations)

SHAP provides mathematically grounded feature attributions with:
- **Consistency**: same feature always has same direction of attribution
- **Local accuracy**: sum of SHAP values + base value = model output
- **Missingness**: features not used contribute 0

**Global (beeswarm) plot** saved at `outputs/plots/shap_summary.png`  
**Per-prediction waterfall** available live in the Streamlit Churn Predictor tab.

### 4.2 Top Features (Expected Based on Domain Knowledge)

| Rank | Feature | Expected Direction |
|------|---------|-------------------|
| 1 | tenure | Lower tenure → higher churn ↑ |
| 2 | Contract | Month-to-month → higher churn ↑ |
| 3 | MonthlyCharges | Higher charges → higher churn ↑ |
| 4 | PaymentRiskScore | Higher score → higher churn ↑ |
| 5 | InternetService_Fiber optic | Fiber optic → higher churn ↑ |
| 6 | AvgMonthlySpend | Very high rate → higher churn ↑ |
| 7 | TechSupport | No support → higher churn ↑ |
| 8 | OnlineSecurity | No security → higher churn ↑ |

---

## 5. Business Impact Analysis

### 5.1 Key Business Metrics

| Metric | Value |
|--------|-------|
| Predicted Churners | — |
| Overall Churn Rate | — |
| Monthly Revenue at Risk | — |
| Annual Revenue at Risk | — |
| Avg Revenue per High-Risk Customer | — |

> *Populated after running `python run_pipeline.py`*

### 5.2 Risk Tier Segmentation

| Tier | Probability | Action |
|------|------------|--------|
| 🟢 Low | < 33% | Routine monitoring |
| 🟡 Medium | 33–66% | Proactive outreach + discount offer |
| 🔴 High | > 66% | Immediate retention call + special offer |

### 5.3 Churn Rate by Contract Type (Expected)

| Contract | Expected Churn Rate |
|---------|-------------------|
| Month-to-month | ~42% |
| One year | ~11% |
| Two year | ~3% |

### 5.4 Business ROI Estimation

Assuming:
- Retention campaign cost: $15/customer
- Average monthly revenue per customer: $65
- Retention campaign success rate: 30%

`ROI = (Customers_retained × Avg_Monthly_Revenue × 12) − Campaign_Cost`

A model with **80% Recall** on a base of 1,869 churners retaining 30% saves:
`1,869 × 0.80 × 0.30 × $65 × 12 ≈ $3.5M annually` vs `$22K campaign cost`

---

## 6. Dashboard Summary

| Tab | Content |
|-----|---------|
| 🏠 Overview | Metric cards, pipeline architecture, feature table |
| 📋 Dataset Insights | Shape, stats, dtypes, missing values |
| 📊 EDA Visualizations | 6 plots with business insights |
| ⚖️ Model Comparison | Metrics table, ROC overlay, PR overlay, hyperparams |
| 🎯 Model Performance | Best model: confusion matrix, business impact plots |
| 🔍 Feature Importance | Native importance + SHAP beeswarm |
| 🔮 Churn Predictor | Live form → probability gauge + risk badge + SHAP waterfall |

---

## 7. Resume Bullet Points

Use the following bullet points (fill in actual metrics from `outputs/models/final_metrics.json`):

---

**Machine Learning Engineer — Churn Prediction**

- Developed an end-to-end customer churn prediction system on the IBM Telco dataset (7,043 records, 21 features) achieving **ROC-AUC = [X.XX]** and **PR-AUC = [X.XX]** using an XGBoost/Random Forest classifier with RandomizedSearchCV hyperparameter tuning

- Engineered 6 novel business features (AvgMonthlySpend, PaymentRiskScore, ServiceCount) increasing model F1 score by ~[X]% over the baseline; applied SMOTE + class_weight strategies to handle 74/26 class imbalance

- Deployed a production-ready Streamlit dashboard with 7 interactive tabs including a live Churn Predictor backed by SHAP explainability, enabling data-driven retention decisions for ~[N] high-risk customers identified per inference

- Quantified **$[X]K/month revenue at risk** from predicted churners and built a risk-tier segmentation system (Low/Medium/High) to prioritize retention campaigns, demonstrating business impact beyond model accuracy

---

## 8. Key Technical Decisions

| Decision | Rationale |
|---------|-----------|
| Stratified split over random split | Preserves minority class in both train/test sets |
| PR-AUC as primary metric | ROC-AUC is optimistic on imbalanced data |
| RandomizedSearchCV over GridSearch | Efficient exploration; O(n_iter) vs O(grid_size) |
| TreeExplainer for RF/XGB SHAP | Exact SHAP values; faster than KernelExplainer |
| `drop_first=True` in get_dummies | Prevents perfect multicollinearity (dummy trap) |
| Scale numericals AFTER OHE | Prevents data leakage from OHE producing numerical columns |
| SMOTE on training data only | Prevents evaluation contamination |
