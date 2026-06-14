"""
app.py
======
Streamlit Dashboard — Customer Churn Prediction System
7 tabs: Overview | Dataset Insights | EDA | Model Comparison |
        Model Performance | Feature Importance | Churn Predictor
"""

import os
import json
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    average_precision_score, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
import joblib

warnings.filterwarnings("ignore")

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction System",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 1px solid #2a2a5a;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(67,217,173,0.08));
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    text-align: center;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(108,99,255,0.25);
}
.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #43D9AD);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label {
    font-size: 0.85rem;
    color: #a0a0c0;
    margin-top: 0.3rem;
    font-weight: 500;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* Risk badge */
.risk-low    { background: linear-gradient(135deg,#1a5f3f,#43D9AD); color:white; padding:0.4rem 1.2rem; border-radius:20px; font-weight:700; font-size:1.1rem; }
.risk-medium { background: linear-gradient(135deg,#7a5c00,#FFB347); color:white; padding:0.4rem 1.2rem; border-radius:20px; font-weight:700; font-size:1.1rem; }
.risk-high   { background: linear-gradient(135deg,#7a1a2e,#FF6584); color:white; padding:0.4rem 1.2rem; border-radius:20px; font-weight:700; font-size:1.1rem; }

/* Section headers */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #43D9AD);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 1rem;
}

/* Info box */
.info-box {
    background: rgba(108,99,255,0.1);
    border-left: 4px solid #6C63FF;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
    color: #c0c0e0;
    font-size: 0.95rem;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: rgba(26,26,46,0.8);
    border-radius: 12px;
    padding: 6px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #a0a0c0;
    font-weight: 500;
    font-size: 0.9rem;
    padding: 0.5rem 1rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6C63FF, #5a52d5) !important;
    color: white !important;
}

/* Plotly chart background */
.js-plotly-plot .plotly .bg { fill: transparent !important; }

/* Dataframe styling */
[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }

/* Buttons */
.stButton button {
    background: linear-gradient(135deg, #6C63FF, #43D9AD);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-size: 1rem;
    padding: 0.6rem 2rem;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(108,99,255,0.4);
}

/* Gauge chart */
.gauge-container { text-align: center; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #1a1a2e; }
::-webkit-scrollbar-thumb { background: #6C63FF; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_PATH = "data/telco_customer_churn.csv"
MODEL_PATH = "outputs/models/best_model.pkl"
SCALER_PATH = "outputs/models/scaler.pkl"
METRICS_PATH = "outputs/models/final_metrics.json"
COMPARISON_PATH = "outputs/models/model_comparison.csv"
PLOTS_DIR = "outputs/plots"

PALETTE = {
    "primary": "#6C63FF", "secondary": "#FF6584",
    "accent": "#43D9AD", "warning": "#FFB347",
    "dark": "#1A1A2E", "mid": "#16213E",
}


# ── Cached Loaders ────────────────────────────────────────────────────────────

@st.cache_data
def load_raw_data() -> Optional[pd.DataFrame]:
    if not os.path.exists(DATA_PATH):
        return None
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn_Binary"] = (df["Churn"] == "Yes").astype(int)
    return df


@st.cache_resource
def load_model_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        return None, None, None, None
    artifact = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return artifact["model"], scaler, artifact["model_name"], artifact.get("feature_names", [])


@st.cache_resource
def load_all_models():
    if not os.path.exists(MODEL_PATH):
        return None
    artifact = joblib.load(MODEL_PATH)
    return artifact.get("all_models", {})


@st.cache_data
def load_final_metrics() -> Optional[Dict]:
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_comparison_df() -> Optional[pd.DataFrame]:
    if not os.path.exists(COMPARISON_PATH):
        return None
    return pd.read_csv(COMPARISON_PATH)


def plot_path(name: str) -> str:
    return os.path.join(PLOTS_DIR, name)


def dark_fig_layout(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="white"), x=0.01),
        paper_bgcolor="rgba(22,33,62,0.6)",
        plot_bgcolor="rgba(22,33,62,0.6)",
        font=dict(color="#c0c0e0", family="Inter"),
        xaxis=dict(gridcolor="#2a2a5a", zerolinecolor="#2a2a5a"),
        yaxis=dict(gridcolor="#2a2a5a", zerolinecolor="#2a2a5a"),
        legend=dict(bgcolor="rgba(26,26,46,0.8)", bordercolor="#333366", borderwidth=1),
        margin=dict(t=60, b=40, l=40, r=40),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("# 📡 Churn Prediction")
    st.markdown("---")

    metrics = load_final_metrics()
    if metrics:
        st.markdown("### 🏆 Best Model")
        st.markdown(f"**{metrics['best_model']}**")
        st.markdown("### 📊 Key Metrics")

        def sidebar_metric(label, value, suffix=""):
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"background:rgba(108,99,255,0.1);border-radius:8px;"
                f"padding:0.4rem 0.8rem;margin:4px 0;'>"
                f"<span style='color:#a0a0c0;font-size:0.85rem;'>{label}</span>"
                f"<span style='color:#6C63FF;font-weight:700;'>{value}{suffix}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        sidebar_metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")
        sidebar_metric("PR-AUC", f"{metrics['pr_auc']:.4f}")
        sidebar_metric("F1 Score", f"{metrics['f1_score']:.4f}")
        sidebar_metric("Accuracy", f"{metrics['accuracy']:.4f}")
        sidebar_metric("Recall", f"{metrics['recall']:.4f}")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "<div class='info-box'>IBM Telco Customer Churn dataset. "
        "Classical ML pipeline with SHAP explainability and business impact analysis.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(
        "<div style='color:#5a5a8a;font-size:0.75rem;text-align:center;'>"
        "Amazon ML School Portfolio Project<br>Customer Churn Prediction</div>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div style='text-align:center; padding: 2rem 0 1rem 0;'>
    <div style='font-size:3rem;'>📡</div>
    <h1 style='background:linear-gradient(90deg,#6C63FF,#43D9AD);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
        background-clip:text;font-size:2.8rem;font-weight:800;margin:0;'>
        Customer Churn Prediction System
    </h1>
    <p style='color:#7a7aaa;font-size:1.05rem;margin-top:0.5rem;'>
        End-to-End ML Pipeline • IBM Telco Dataset • SHAP Explainability • Business Impact
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────────────────────────────────────

tabs = st.tabs([
    "🏠 Overview",
    "📋 Dataset Insights",
    "📊 EDA Visualizations",
    "⚖️ Model Comparison",
    "🎯 Model Performance",
    "🔍 Feature Importance",
    "🔮 Churn Predictor",
])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════

with tabs[0]:
    st.markdown('<div class="section-header">Project Overview</div>', unsafe_allow_html=True)

    df_raw = load_raw_data()
    metrics = load_final_metrics()

    # Top metric cards
    col1, col2, col3, col4, col5 = st.columns(5)
    cards = [
        (col1, metrics["roc_auc"] if metrics else "—", "ROC-AUC"),
        (col2, metrics["pr_auc"] if metrics else "—", "PR-AUC"),
        (col3, metrics["f1_score"] if metrics else "—", "F1 Score"),
        (col4, f"{df_raw.shape[0]:,}" if df_raw is not None else "—", "Total Records"),
        (col5, metrics["n_features"] if metrics else "—", "Features Used"),
    ]
    for col, val, label in cards:
        with col:
            val_str = f"{val:.4f}" if isinstance(val, float) else str(val)
            st.markdown(
                f"<div class='metric-card'><div class='metric-value'>{val_str}</div>"
                f"<div class='metric-label'>{label}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([1, 1])
    with col_l:
        st.markdown("### 🎯 Problem Statement")
        st.markdown("""
        <div class='info-box'>
        Customer churn is one of the most costly problems in subscription businesses.
        Identifying at-risk customers <em>before</em> they leave allows targeted retention
        campaigns that are significantly cheaper than acquiring new customers.
        <br><br>
        This system predicts <strong>whether a telecom customer will churn</strong> using
        21 behavioral and demographic features from the IBM Telco dataset.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 🔧 Pipeline Architecture")
        st.markdown("""
        <div class='info-box'>
        <strong>1. Data Preprocessing</strong> — Missing values, duplicates, outlier capping, encoding<br>
        <strong>2. Feature Engineering</strong> — 6 derived business features (AvgMonthlySpend, etc.)<br>
        <strong>3. Model Training</strong> — LR, RF, XGBoost with RandomizedSearchCV + SMOTE<br>
        <strong>4. Evaluation</strong> — Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC<br>
        <strong>5. Explainability</strong> — SHAP global + per-prediction explanations<br>
        <strong>6. Business Impact</strong> — Revenue at risk, risk segmentation
        </div>
        """, unsafe_allow_html=True)

    with col_r:
        st.markdown("### 🏆 Best Model Info")
        if metrics:
            st.markdown(f"""
            <div class='info-box'>
            <strong>Model:</strong> {metrics['best_model']}<br><br>
            <strong>Selection Criterion:</strong> Composite Score = 0.6 × ROC-AUC + 0.4 × F1<br><br>
            <strong>Dataset Size:</strong> {metrics['dataset_size']:,} customers<br><br>
            <strong>Features:</strong> {metrics['n_features']} (including 6 engineered)<br><br>
            <strong>SMOTE Applied:</strong> {'Yes' if metrics.get('smote_used') else 'No'}<br><br>
            <strong>CV ROC-AUC:</strong> {metrics['cv_roc_auc']:.4f}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### 🔑 Top Features")
            top_f = metrics.get("top_features", [])
            for i, feat in enumerate(top_f[:5], 1):
                st.markdown(
                    f"<div style='background:rgba(108,99,255,0.08);border-radius:8px;"
                    f"padding:0.35rem 0.8rem;margin:4px 0;color:#c0c0e0;font-size:0.9rem;'>"
                    f"<strong style='color:#6C63FF;'>#{i}</strong>  {feat}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("Run `python run_pipeline.py` to train the model first.")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🔬 Engineered Features")
    feat_data = {
        "Feature": ["AvgMonthlySpend", "ContractLengthScore", "ServiceCount",
                    "HasOnlineServices", "HasSecurityServices", "PaymentRiskScore"],
        "Formula / Logic": [
            "TotalCharges / (tenure + ε)", "Month-to-Month=1, 1yr=2, 2yr=3",
            "Count of active add-on services", "1 if any streaming/backup active",
            "1 if any security/protection active", "PaymentRisk + (4 - ContractScore)"],
        "Business Insight": [
            "True spending rate per month", "Commitment level proxy",
            "Customer engagement depth", "Digital service adoption",
            "Security awareness indicator", "Composite churn risk signal"],
    }
    st.dataframe(pd.DataFrame(feat_data), use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — DATASET INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════

with tabs[1]:
    st.markdown('<div class="section-header">Dataset Insights</div>', unsafe_allow_html=True)

    df_raw = load_raw_data()
    if df_raw is None:
        st.warning("⚠️ Dataset not found. Place `telco_customer_churn.csv` in the `data/` directory.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        stat_cards = [
            (col1, f"{df_raw.shape[0]:,}", "Total Customers"),
            (col2, f"{df_raw.shape[1]}", "Total Features"),
            (col3, f"{df_raw['Churn_Binary'].sum():,}", "Churned Customers"),
            (col4, f"{df_raw['Churn_Binary'].mean()*100:.1f}%", "Churn Rate"),
        ]
        for col, val, label in stat_cards:
            with col:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{val}</div>"
                    f"<div class='metric-label'>{label}</div></div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)

        col_l, col_r = st.columns([1, 1])
        with col_l:
            st.markdown("#### 📋 Dataset Sample")
            st.dataframe(df_raw.head(10), use_container_width=True, height=300)

        with col_r:
            st.markdown("#### 📊 Numerical Statistics")
            num_stats = df_raw[["tenure", "MonthlyCharges", "TotalCharges"]].describe().round(2)
            st.dataframe(num_stats, use_container_width=True)

            st.markdown("#### ❓ Missing Values")
            missing = df_raw.isnull().sum()
            missing_df = missing[missing > 0].reset_index()
            if missing_df.empty:
                st.success("✅ No missing values in the dataset!")
            else:
                missing_df.columns = ["Feature", "Missing Count"]
                st.dataframe(missing_df, use_container_width=True, hide_index=True)

        st.markdown("#### 📐 Column Data Types")
        dtypes_df = pd.DataFrame({
            "Column": df_raw.columns,
            "Dtype": df_raw.dtypes.values.astype(str),
            "Unique Values": [df_raw[c].nunique() for c in df_raw.columns],
            "Sample": [str(df_raw[c].iloc[0]) for c in df_raw.columns],
        })
        st.dataframe(dtypes_df, use_container_width=True, hide_index=True, height=350)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — EDA VISUALIZATIONS
# ═════════════════════════════════════════════════════════════════════════════

with tabs[2]:
    st.markdown('<div class="section-header">Exploratory Data Analysis</div>', unsafe_allow_html=True)

    eda_plots = [
        ("churn_distribution.png", "Churn Distribution",
         "Shows the class imbalance: ~26% churn vs 74% no-churn. Motivates class_weight and SMOTE."),
        ("correlation_heatmap.png", "Correlation Heatmap",
         "Top 20 features by correlation with Churn. tenure and MonthlyCharges are key drivers."),
        ("churn_by_contract.png", "Churn by Contract Type",
         "Month-to-month customers churn at 3x the rate of two-year customers."),
        ("churn_by_payment_method.png", "Churn by Payment Method",
         "Electronic check users show highest churn — a strong behavioral signal."),
        ("tenure_vs_churn.png", "Tenure vs Churn",
         "New customers (low tenure) are far more likely to churn — retention window is critical."),
        ("monthly_charges_vs_churn.png", "Monthly Charges vs Churn",
         "Higher-paying customers show elevated churn, possibly due to better competitive offers."),
    ]

    for i in range(0, len(eda_plots), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(eda_plots):
                fname, title, insight = eda_plots[i + j]
                fpath = plot_path(fname)
                with col:
                    st.markdown(f"#### {title}")
                    if os.path.exists(fpath):
                        st.image(fpath, use_container_width=True)
                        st.markdown(
                            f"<div class='info-box'>💡 {insight}</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.info(f"Run `python run_pipeline.py` to generate this plot.")
        st.markdown("<br>", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL COMPARISON
# ═════════════════════════════════════════════════════════════════════════════

with tabs[3]:
    st.markdown('<div class="section-header">Model Comparison</div>', unsafe_allow_html=True)

    comp_df = load_comparison_df()
    all_models = load_all_models()

    if comp_df is None or all_models is None:
        st.info("Run `python run_pipeline.py` to train all models first.")
    else:
        # Metrics table
        st.markdown("#### 📊 Metrics Comparison Table")
        display_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC", "CV_ROC_AUC"]
        display_cols = [c for c in display_cols if c in comp_df.columns]

        def highlight_best(s):
            is_max = s == s.max()
            return ["background: linear-gradient(135deg,rgba(67,217,173,0.25),rgba(108,99,255,0.15)); color:#43D9AD; font-weight:700"
                    if v else "" for v in is_max]

        styled = comp_df[display_cols].style.apply(highlight_best).format("{:.4f}")
        st.dataframe(styled, use_container_width=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_l, col_r = st.columns(2)

        with col_l:
            # ROC Curve Comparison
            st.markdown("#### 📈 ROC Curve Comparison")
            roc_path = plot_path("roc_curve_comparison.png")
            if os.path.exists(roc_path):
                st.image(roc_path, use_container_width=True)
            else:
                st.info("ROC curve plot not yet generated.")

        with col_r:
            # PR Curve Comparison
            st.markdown("#### 📉 Precision-Recall Curve Comparison")
            pr_path = plot_path("pr_curve_comparison.png")
            if os.path.exists(pr_path):
                st.image(pr_path, use_container_width=True)
            else:
                st.info("PR curve plot not yet generated.")

        # Bar comparison (interactive)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### 🔢 Interactive Metric Comparison")
        metric_choice = st.selectbox(
            "Select metric to compare:",
            ["ROC_AUC", "PR_AUC", "F1", "Recall", "Precision", "Accuracy"],
            index=0,
            key="metric_compare",
        )
        if metric_choice in comp_df.columns:
            fig = go.Figure()
            colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["warning"]]
            for (idx, row), color in zip(comp_df.iterrows(), colors):
                fig.add_trace(go.Bar(
                    name=idx,
                    x=[idx],
                    y=[row[metric_choice]],
                    marker_color=color,
                    text=[f"{row[metric_choice]:.4f}"],
                    textposition="outside",
                    textfont=dict(color="white", size=13),
                ))
            fig = dark_fig_layout(fig, f"{metric_choice} Comparison")
            fig.update_layout(yaxis_range=[0, 1], showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Best params
        if "Best_Params" in comp_df.columns:
            st.markdown("#### ⚙️ Best Hyperparameters (RandomizedSearchCV)")
            for idx, row in comp_df.iterrows():
                with st.expander(f"🔧 {idx} — Best Parameters"):
                    st.code(row.get("Best_Params", "N/A"), language="python")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 5 — MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════

with tabs[4]:
    st.markdown('<div class="section-header">Best Model Performance</div>', unsafe_allow_html=True)

    metrics = load_final_metrics()
    if metrics is None:
        st.info("Run `python run_pipeline.py` first.")
    else:
        st.markdown(f"### 🏆 Best Model: **{metrics['best_model']}**")

        col1, col2, col3, col4, col5, col6 = st.columns(6)
        perf_cards = [
            (col1, metrics["accuracy"], "Accuracy"),
            (col2, metrics["precision"], "Precision"),
            (col3, metrics["recall"], "Recall"),
            (col4, metrics["f1_score"], "F1 Score"),
            (col5, metrics["roc_auc"], "ROC-AUC"),
            (col6, metrics["pr_auc"], "PR-AUC"),
        ]
        for col, val, label in perf_cards:
            with col:
                st.markdown(
                    f"<div class='metric-card'><div class='metric-value'>{val:.4f}</div>"
                    f"<div class='metric-label'>{label}</div></div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)

        # Confusion Matrix
        cm_name = metrics["best_model"].replace(" ", "_").lower()
        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("#### Confusion Matrix")
            cm_path = plot_path(f"confusion_matrix_{cm_name}.png")
            if os.path.exists(cm_path):
                st.image(cm_path, use_container_width=True)
            else:
                st.info("Confusion matrix not yet generated.")

        with col_r:
            st.markdown("#### Business Impact Analysis")
            rev_path = plot_path("revenue_at_risk.png")
            if os.path.exists(rev_path):
                st.image(rev_path, use_container_width=True)
            else:
                st.info("Business impact plot not yet generated.")

        col_l2, col_r2 = st.columns(2)
        with col_l2:
            risk_path = plot_path("churn_risk_distribution.png")
            if os.path.exists(risk_path):
                st.markdown("#### Risk Distribution")
                st.image(risk_path, use_container_width=True)
        with col_r2:
            st.markdown("#### 📋 Interpretation Guide")
            st.markdown("""
            <div class='info-box'>
            <strong>PR-AUC</strong> is the primary metric for imbalanced datasets.
            A high PR-AUC means the model correctly identifies churners
            without excessive false alarms.<br><br>
            <strong>Recall</strong> is critical for churn: missing a churner
            costs ~5× more than incorrectly flagging a loyal customer.<br><br>
            <strong>Risk Tiers:</strong><br>
            🟢 Low (&lt;33%) — Monitor quarterly<br>
            🟡 Medium (33–66%) — Proactive outreach<br>
            🔴 High (&gt;66%) — Immediate retention offer
            </div>
            """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 6 — FEATURE IMPORTANCE
# ═════════════════════════════════════════════════════════════════════════════

with tabs[5]:
    st.markdown('<div class="section-header">Feature Importance & Explainability</div>', unsafe_allow_html=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("#### 📊 Feature Importance (Model-Native)")
        fi_path = plot_path("feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    with col_r:
        st.markdown("#### 🎯 SHAP Global Summary")
        shap_path = plot_path("shap_summary.png")
        if os.path.exists(shap_path):
            st.image(shap_path, use_container_width=True)
        else:
            st.info("Run the pipeline to generate this plot.")

    st.markdown("<br>", unsafe_allow_html=True)
    metrics = load_final_metrics()
    if metrics and metrics.get("top_features"):
        st.markdown("#### 🏅 Top 10 Features Driving Churn")
        top_feats = metrics["top_features"]
        cols = st.columns(5)
        for i, feat in enumerate(top_feats):
            col = cols[i % 5]
            with col:
                rank_color = "#6C63FF" if i < 3 else "#43D9AD" if i < 6 else "#FFB347"
                st.markdown(
                    f"<div style='background:rgba(26,26,46,0.8);border:1px solid {rank_color};"
                    f"border-radius:10px;padding:0.8rem;text-align:center;margin:4px 0;'>"
                    f"<div style='color:{rank_color};font-size:1.4rem;font-weight:800;'>#{i+1}</div>"
                    f"<div style='color:#c0c0e0;font-size:0.8rem;margin-top:0.3rem;'>{feat}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("#### 💡 SHAP Interpretation Guide")
    st.markdown("""
    <div class='info-box'>
    <strong>SHAP (SHapley Additive exPlanations)</strong> decomposes each prediction into
    the contribution of each feature, guaranteeing consistency and local accuracy.<br><br>
    • <strong>Beeswarm plot</strong>: Each dot is a customer. Color = feature value (red=high, blue=low).
      X position = SHAP value (positive = pushes toward churn).<br><br>
    • <strong>Feature with highest |SHAP|</strong> has the most influence on average.<br><br>
    • This satisfies DARPA-level explainability requirements for production ML systems.
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 7 — CHURN PREDICTOR
# ═════════════════════════════════════════════════════════════════════════════

with tabs[6]:
    st.markdown('<div class="section-header">🔮 Live Churn Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='info-box'>Enter customer details below to predict churn probability, "
        "risk level, and receive a SHAP-based explanation.</div><br>",
        unsafe_allow_html=True,
    )

    model, scaler, model_name, feature_names = load_model_artifacts()
    if model is None:
        st.warning("⚠️ Model not found. Please run `python run_pipeline.py` first.")
    else:
        with st.form("predictor_form"):
            st.markdown("#### 👤 Customer Demographics")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                gender = st.selectbox("Gender", ["Male", "Female"], key="pred_gender")
            with c2:
                senior = st.selectbox("Senior Citizen", ["No", "Yes"], key="pred_senior")
            with c3:
                partner = st.selectbox("Partner", ["No", "Yes"], key="pred_partner")
            with c4:
                dependents = st.selectbox("Dependents", ["No", "Yes"], key="pred_dep")

            st.markdown("#### 📞 Account Information")
            c5, c6, c7 = st.columns(3)
            with c5:
                tenure = st.slider("Tenure (months)", 0, 72, 12, key="pred_tenure")
            with c6:
                monthly_charges = st.slider("Monthly Charges ($)", 18.0, 120.0, 65.0, step=0.5, key="pred_mc")
            with c7:
                total_charges = st.number_input("Total Charges ($)", min_value=0.0,
                                                value=float(monthly_charges * tenure),
                                                key="pred_tc")

            st.markdown("#### 📄 Contract & Payment")
            c8, c9, c10 = st.columns(3)
            with c8:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="pred_contract")
            with c9:
                payment = st.selectbox("Payment Method",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    key="pred_payment")
            with c10:
                paperless = st.selectbox("Paperless Billing", ["No", "Yes"], key="pred_paper")

            st.markdown("#### 🌐 Services")
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                phone = st.selectbox("Phone Service", ["No", "Yes"], key="pred_phone")
                multi_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], key="pred_ml")
            with s2:
                internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], key="pred_inet")
                online_sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"], key="pred_os")
            with s3:
                online_bkp = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], key="pred_ob")
                device_prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], key="pred_dp")
            with s4:
                tech_sup = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], key="pred_ts")
                stream_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], key="pred_stv")

            stream_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], key="pred_sm")

            submitted = st.form_submit_button("🔮 Predict Churn", use_container_width=True)

        if submitted:
            customer = {
                "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
                "Partner": partner, "Dependents": dependents, "tenure": tenure,
                "PhoneService": phone, "MultipleLines": multi_lines,
                "InternetService": internet, "OnlineSecurity": online_sec,
                "OnlineBackup": online_bkp, "DeviceProtection": device_prot,
                "TechSupport": tech_sup, "StreamingTV": stream_tv,
                "StreamingMovies": stream_movies, "Contract": contract,
                "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly_charges, "TotalCharges": total_charges,
            }

            try:
                from src.predict import predict_single, explain_single

                with st.spinner("Running prediction …"):
                    result = predict_single(customer, model, scaler, feature_names)

                st.markdown("---")
                st.markdown("### 📊 Prediction Results")

                rcol1, rcol2, rcol3 = st.columns(3)

                with rcol1:
                    prob_pct = result["churn_probability"] * 100
                    gauge = go.Figure(go.Indicator(
                        mode="gauge+number+delta",
                        value=prob_pct,
                        domain={"x": [0, 1], "y": [0, 1]},
                        number={"suffix": "%", "font": {"size": 36, "color": "white"}},
                        title={"text": "Churn Probability", "font": {"color": "#c0c0e0", "size": 14}},
                        gauge={
                            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#5a5a8a"},
                            "bar": {"color": PALETTE["primary"]},
                            "bgcolor": PALETTE["mid"],
                            "borderwidth": 0,
                            "steps": [
                                {"range": [0, 33], "color": "rgba(67,217,173,0.2)"},
                                {"range": [33, 66], "color": "rgba(255,179,71,0.2)"},
                                {"range": [66, 100], "color": "rgba(255,101,132,0.2)"},
                            ],
                            "threshold": {
                                "line": {"color": PALETTE["secondary"], "width": 4},
                                "thickness": 0.75,
                                "value": prob_pct,
                            },
                        },
                    ))
                    gauge.update_layout(
                        paper_bgcolor="rgba(22,33,62,0.6)",
                        font={"color": "white"},
                        height=280,
                        margin=dict(t=30, b=0, l=20, r=20),
                    )
                    st.plotly_chart(gauge, use_container_width=True)

                with rcol2:
                    pred_label = result["churn_label"]
                    risk = result["risk_level"]
                    pred_color = "#FF6584" if result["churn_prediction"] == 1 else "#43D9AD"
                    risk_css = f"risk-{risk.lower()}"

                    st.markdown(
                        f"<div style='text-align:center;padding:1.5rem;'>"
                        f"<div style='font-size:0.9rem;color:#a0a0c0;margin-bottom:0.5rem;'>PREDICTION</div>"
                        f"<div style='font-size:2rem;font-weight:800;color:{pred_color};'>{pred_label}</div>"
                        f"<br>"
                        f"<div style='font-size:0.9rem;color:#a0a0c0;margin-bottom:0.5rem;'>RISK LEVEL</div>"
                        f"<span class='{risk_css}'>{risk} Risk</span>"
                        f"<br><br>"
                        f"<div style='font-size:0.9rem;color:#a0a0c0;margin-bottom:0.3rem;'>CHURN PROBABILITY</div>"
                        f"<div style='font-size:2.5rem;font-weight:800;color:{PALETTE['primary']};'>"
                        f"{result['churn_probability']:.1%}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

                with rcol3:
                    rec_map = {
                        "Low": ("✅", "#43D9AD", "No immediate action required.",
                                "• Schedule routine satisfaction check\n• Monitor for plan upgrades"),
                        "Medium": ("⚠️", "#FFB347", "Proactive outreach recommended.",
                                   "• Offer loyalty discount\n• Survey satisfaction\n• Upgrade incentive"),
                        "High": ("🚨", "#FF6584", "Immediate retention action needed!",
                                 "• Personal call from account manager\n• Special retention offer\n• Service upgrade at reduced cost"),
                    }
                    icon, color, headline, actions = rec_map[risk]
                    st.markdown(
                        f"<div style='background:rgba(26,26,46,0.8);border:1px solid {color};"
                        f"border-radius:12px;padding:1.2rem;'>"
                        f"<div style='font-size:2rem;text-align:center;'>{icon}</div>"
                        f"<div style='color:{color};font-weight:700;font-size:1rem;"
                        f"text-align:center;margin:0.5rem 0;'>{headline}</div>"
                        f"<div style='color:#a0a0c0;font-size:0.88rem;white-space:pre-line;'>"
                        f"{actions}</div></div>",
                        unsafe_allow_html=True,
                    )

                # SHAP Explanation
                st.markdown("---")
                st.markdown("### 🔍 SHAP Feature Explanation")
                with st.spinner("Computing SHAP values …"):
                    shap_result = explain_single(customer, model, model_name, scaler, feature_names)

                if shap_result:
                    feat_names = shap_result["feature_names"]
                    shap_vals = shap_result["shap_values"]

                    colors_shap = [PALETTE["secondary"] if v > 0 else PALETTE["accent"] for v in shap_vals]
                    fig_shap = go.Figure(go.Bar(
                        y=feat_names[::-1],
                        x=shap_vals[::-1],
                        orientation="h",
                        marker_color=colors_shap[::-1],
                        text=[f"{v:+.4f}" for v in shap_vals[::-1]],
                        textposition="outside",
                        textfont=dict(color="white", size=11),
                    ))
                    fig_shap = dark_fig_layout(fig_shap,
                        "SHAP Values — Top 10 Features for This Customer")
                    fig_shap.update_layout(height=420)
                    fig_shap.add_vline(x=0, line_color="white", line_dash="dash", opacity=0.5)
                    st.plotly_chart(fig_shap, use_container_width=True)

                    shap_legend_html = (
                        "<div class='info-box'>"
                        f"<span style='color:{PALETTE['secondary']};font-weight:700;'>🔴 Positive SHAP</span> "
                        "= pushes prediction toward churn &nbsp;|&nbsp; "
                        f"<span style='color:{PALETTE['accent']};font-weight:700;'>🟢 Negative SHAP</span> "
                        "= pushes prediction away from churn"
                        "</div>"
                    )
                    st.markdown(shap_legend_html, unsafe_allow_html=True)
                else:
                    st.info("SHAP explanation unavailable (install `shap` to enable).")

            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.info("Ensure the pipeline has been run: `python run_pipeline.py`")
