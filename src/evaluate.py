"""
evaluate.py
===========
Evaluation, EDA, explainability, and business impact analysis
for the Customer Churn Prediction System.

Generates:
  EDA Plots (outputs/plots/):
    churn_distribution.png
    correlation_heatmap.png
    churn_by_contract.png
    churn_by_payment_method.png
    tenure_vs_churn.png
    monthly_charges_vs_churn.png

  Model Eval Plots (per model):
    confusion_matrix_{model_name}.png
    roc_curve_comparison.png
    pr_curve_comparison.png

  Explainability Plots:
    feature_importance.png
    shap_summary.png

  Business Impact Plots:
    revenue_at_risk.png
    churn_risk_distribution.png
"""

import os
import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# â”€â”€ Style â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
PLOTS_DIR = "outputs/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

PALETTE = {
    "primary":   "#6C63FF",
    "secondary": "#FF6584",
    "accent":    "#43D9AD",
    "warning":   "#FFB347",
    "dark":      "#1A1A2E",
    "mid":       "#16213E",
    "light":     "#E0E0E0",
    "churn_yes": "#FF6584",
    "churn_no":  "#6C63FF",
}

def _apply_dark_style(ax: plt.Axes, fig: plt.Figure) -> None:
    """Apply consistent dark-theme styling to any axes object."""
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])
    ax.tick_params(colors=PALETTE["light"], labelsize=10)
    ax.xaxis.label.set_color(PALETTE["light"])
    ax.yaxis.label.set_color(PALETTE["light"])
    ax.title.set_color(PALETTE["light"])
    for spine in ax.spines.values():
        spine.set_edgecolor("#333366")

def _save(fig: plt.Figure, filename: str) -> None:
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info(f"Plot saved -> {path}")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 1. EDA Plots
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def plot_churn_distribution(df: pd.DataFrame) -> None:
    """1. Churn class distribution bar + pie chart."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Churn Distribution", fontsize=16, color=PALETTE["light"], fontweight="bold")
    fig.patch.set_facecolor(PALETTE["dark"])

    counts = df["Churn"].value_counts()
    labels = ["No Churn", "Churn"]
    colors = [PALETTE["churn_no"], PALETTE["churn_yes"]]

    # Bar chart
    ax = axes[0]
    ax.set_facecolor(PALETTE["mid"])
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="none", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                f"{val:,}", ha="center", va="bottom", color=PALETTE["light"], fontweight="bold")
    ax.set_ylabel("Count", color=PALETTE["light"])
    ax.set_title("Absolute Counts", color=PALETTE["light"])
    _apply_dark_style(ax, fig)

    # Pie chart
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["mid"])
    wedges, texts, autotexts = ax2.pie(
        counts.values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        textprops={"color": PALETTE["light"]},
        wedgeprops={"edgecolor": PALETTE["dark"], "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_color(PALETTE["dark"])
    ax2.set_title("Class Proportions", color=PALETTE["light"])
    fig.patch.set_facecolor(PALETTE["dark"])

    plt.tight_layout()
    _save(fig, "churn_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """2. Correlation heatmap for numerical + engineered features."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Limit to 20 most correlated with Churn for readability
    if "Churn" in num_cols and len(num_cols) > 20:
        corr_with_churn = df[num_cols].corr()["Churn"].abs().sort_values(ascending=False)
        num_cols = corr_with_churn.head(20).index.tolist()

    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 12))
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])

    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0,
        linewidths=0.5, linecolor="#333366",
        ax=ax, cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Heatmap\n(Top 20 features by |corr| with Churn)",
                 color=PALETTE["light"], fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(colors=PALETTE["light"], labelsize=9)

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=PALETTE["light"])

    plt.tight_layout()
    _save(fig, "correlation_heatmap.png")


def plot_churn_by_contract(df_raw: pd.DataFrame) -> None:
    """3. Churn rate by contract type."""
    # Works with raw (pre-OHE) data
    col = "Contract" if "Contract" in df_raw.columns else None
    if col is None:
        logger.warning("Contract column not found â€” skipping churn_by_contract plot.")
        return

    churn_col = "Churn"
    grouped = df_raw.groupby(col)[churn_col].agg(["mean", "count"]).reset_index()
    grouped.columns = [col, "Churn Rate", "Count"]
    grouped["Churn Rate"] *= 100
    grouped = grouped.sort_values("Churn Rate", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])

    bars = ax.bar(grouped[col], grouped["Churn Rate"],
                  color=[PALETTE["churn_yes"], PALETTE["warning"], PALETTE["accent"]],
                  edgecolor="none", width=0.5)
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{row['Churn Rate']:.1f}%\n(n={row['Count']:,})",
                ha="center", va="bottom", color=PALETTE["light"], fontsize=10)

    ax.set_ylabel("Churn Rate (%)", color=PALETTE["light"])
    ax.set_xlabel("Contract Type", color=PALETTE["light"])
    ax.set_title("Churn Rate by Contract Type", color=PALETTE["light"], fontsize=14, fontweight="bold")
    ax.set_ylim(0, grouped["Churn Rate"].max() * 1.25)
    _apply_dark_style(ax, fig)
    plt.tight_layout()
    _save(fig, "churn_by_contract.png")


def plot_churn_by_payment_method(df_raw: pd.DataFrame) -> None:
    """4. Churn rate by payment method."""
    col = "PaymentMethod" if "PaymentMethod" in df_raw.columns else None
    if col is None:
        logger.warning("PaymentMethod column not found â€” skipping plot.")
        return

    churn_col = "Churn"
    grouped = df_raw.groupby(col)[churn_col].agg(["mean", "count"]).reset_index()
    grouped.columns = [col, "Churn Rate", "Count"]
    grouped["Churn Rate"] *= 100
    grouped = grouped.sort_values("Churn Rate", ascending=False)

    colors = [PALETTE["churn_yes"], PALETTE["warning"], PALETTE["accent"], PALETTE["primary"]]
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])

    bars = ax.barh(grouped[col], grouped["Churn Rate"],
                   color=colors[:len(grouped)], edgecolor="none", height=0.5)
    for bar, (_, row) in zip(bars, grouped.iterrows()):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                f"{row['Churn Rate']:.1f}%  (n={row['Count']:,})",
                va="center", color=PALETTE["light"], fontsize=10)

    ax.set_xlabel("Churn Rate (%)", color=PALETTE["light"])
    ax.set_title("Churn Rate by Payment Method", color=PALETTE["light"], fontsize=14, fontweight="bold")
    ax.set_xlim(0, grouped["Churn Rate"].max() * 1.35)
    _apply_dark_style(ax, fig)
    plt.tight_layout()
    _save(fig, "churn_by_payment_method.png")


def plot_tenure_vs_churn(df_raw: pd.DataFrame) -> None:
    """5. Tenure distribution by churn status."""
    churn_col = "Churn"
    tenure_col = "tenure"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PALETTE["dark"])
    fig.suptitle("Tenure vs Churn", color=PALETTE["light"], fontsize=14, fontweight="bold")

    # KDE plot
    ax = axes[0]
    ax.set_facecolor(PALETTE["mid"])
    for churn_val, color, label in [
        (0, PALETTE["churn_no"], "No Churn"),
        (1, PALETTE["churn_yes"], "Churn"),
    ]:
        subset = df_raw[df_raw[churn_col] == churn_val][tenure_col]
        ax.hist(subset, bins=30, alpha=0.7, color=color, label=label, edgecolor="none")
    ax.set_xlabel("Tenure (months)", color=PALETTE["light"])
    ax.set_ylabel("Count", color=PALETTE["light"])
    ax.set_title("Tenure Distribution by Churn", color=PALETTE["light"])
    ax.legend(facecolor=PALETTE["mid"], labelcolor=PALETTE["light"])
    _apply_dark_style(ax, fig)

    # Box plot
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["mid"])
    churn_tenures = [
        df_raw[df_raw[churn_col] == 0][tenure_col].values,
        df_raw[df_raw[churn_col] == 1][tenure_col].values,
    ]
    bp = ax2.boxplot(churn_tenures, patch_artist=True,
                     tick_labels=["No Churn", "Churn"],
                     medianprops={"color": PALETTE["accent"], "linewidth": 2})
    for patch, color in zip(bp["boxes"], [PALETTE["churn_no"], PALETTE["churn_yes"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel("Tenure (months)", color=PALETTE["light"])
    ax2.set_title("Tenure Box Plot by Churn", color=PALETTE["light"])
    _apply_dark_style(ax2, fig)

    plt.tight_layout()
    _save(fig, "tenure_vs_churn.png")


def plot_monthly_charges_vs_churn(df_raw: pd.DataFrame) -> None:
    """6. Monthly charges distribution by churn status."""
    churn_col = "Churn"
    charge_col = "MonthlyCharges"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PALETTE["dark"])
    fig.suptitle("Monthly Charges vs Churn", color=PALETTE["light"], fontsize=14, fontweight="bold")

    # Violin plot
    ax = axes[0]
    ax.set_facecolor(PALETTE["mid"])
    churn_charges = [
        df_raw[df_raw[churn_col] == 0][charge_col].values,
        df_raw[df_raw[churn_col] == 1][charge_col].values,
    ]
    parts = ax.violinplot(churn_charges, positions=[0, 1], showmedians=True)
    for i, (pc, color) in enumerate(zip(parts["bodies"], [PALETTE["churn_no"], PALETTE["churn_yes"]])):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
    parts["cmedians"].set_color(PALETTE["accent"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No Churn", "Churn"])
    ax.set_ylabel("Monthly Charges ($)", color=PALETTE["light"])
    ax.set_title("Distribution by Churn", color=PALETTE["light"])
    _apply_dark_style(ax, fig)

    # Avg monthly charges per tenure bin
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["mid"])
    df_raw = df_raw.copy()
    df_raw["tenure_bin"] = pd.cut(df_raw["tenure"], bins=6, precision=0)
    pivot = df_raw.groupby(["tenure_bin", churn_col])[charge_col].mean().reset_index()
    for churn_val, color, label in [(0, PALETTE["churn_no"], "No Churn"), (1, PALETTE["churn_yes"], "Churn")]:
        subset = pivot[pivot[churn_col] == churn_val]
        ax2.plot(range(len(subset)), subset[charge_col].values,
                 marker="o", color=color, label=label, linewidth=2)
    ax2.set_xlabel("Tenure Bin (low â†’ high)", color=PALETTE["light"])
    ax2.set_ylabel("Avg Monthly Charges ($)", color=PALETTE["light"])
    ax2.set_title("Avg Charges by Tenure Segment", color=PALETTE["light"])
    ax2.legend(facecolor=PALETTE["mid"], labelcolor=PALETTE["light"])
    _apply_dark_style(ax2, fig)

    plt.tight_layout()
    _save(fig, "monthly_charges_vs_churn.png")


def generate_eda_plots(df_raw: pd.DataFrame) -> None:
    """Run all 6 EDA plot generators."""
    logger.info("Generating EDA plots â€¦")
    plot_churn_distribution(df_raw)
    plot_correlation_heatmap(df_raw)
    plot_churn_by_contract(df_raw)
    plot_churn_by_payment_method(df_raw)
    plot_tenure_vs_churn(df_raw)
    plot_monthly_charges_vs_churn(df_raw)
    logger.info("All 6 EDA plots generated âœ“")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 2. Model Evaluation Plots
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def plot_confusion_matrix(
    model: Any, X_test: Any, y_test: Any, model_name: str
) -> None:
    """Confusion matrix heatmap for a single model."""
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax, linewidths=1, linecolor="#333366",
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 14, "weight": "bold", "color": "white"},
    )
    ax.set_xlabel("Predicted", color=PALETTE["light"])
    ax.set_ylabel("Actual", color=PALETTE["light"])
    ax.set_title(f"Confusion Matrix â€” {model_name}", color=PALETTE["light"],
                 fontsize=13, fontweight="bold")
    ax.tick_params(colors=PALETTE["light"])
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=PALETTE["light"])

    plt.tight_layout()
    fname = f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
    _save(fig, fname)


def plot_roc_curve_comparison(
    trained_models: Dict[str, Any],
    X_test: Any,
    y_test: Any,
) -> None:
    """ROC curve overlay for all models."""
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])

    colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["warning"]]
    for (name, model), color in zip(trained_models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{name}  (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "w--", linewidth=1, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", color=PALETTE["light"])
    ax.set_ylabel("True Positive Rate", color=PALETTE["light"])
    ax.set_title("ROC Curve Comparison", color=PALETTE["light"], fontsize=14, fontweight="bold")
    ax.legend(facecolor=PALETTE["mid"], labelcolor=PALETTE["light"], fontsize=11)
    ax.grid(True, color="#333366", alpha=0.4)
    _apply_dark_style(ax, fig)
    plt.tight_layout()
    _save(fig, "roc_curve_comparison.png")


def plot_pr_curve_comparison(
    trained_models: Dict[str, Any],
    X_test: Any,
    y_test: Any,
) -> None:
    """Precision-Recall curve overlay for all models."""
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(PALETTE["dark"])
    ax.set_facecolor(PALETTE["mid"])

    colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["warning"]]
    for (name, model), color in zip(trained_models.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        ax.plot(recall, precision, color=color, linewidth=2.5,
                label=f"{name}  (PR-AUC = {pr_auc:.4f})")

    baseline = y_test.mean()
    ax.axhline(y=baseline, color="white", linestyle="--", linewidth=1,
               alpha=0.5, label=f"Baseline ({baseline:.2f})")
    ax.set_xlabel("Recall", color=PALETTE["light"])
    ax.set_ylabel("Precision", color=PALETTE["light"])
    ax.set_title("Precision-Recall Curve Comparison", color=PALETTE["light"], fontsize=14, fontweight="bold")
    ax.legend(facecolor=PALETTE["mid"], labelcolor=PALETTE["light"], fontsize=11)
    ax.grid(True, color="#333366", alpha=0.4)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    _apply_dark_style(ax, fig)
    plt.tight_layout()
    _save(fig, "pr_curve_comparison.png")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 3. Explainability Plots
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def plot_feature_importance(
    model: Any,
    feature_names: List[str],
    model_name: str,
    top_n: int = 20,
) -> None:
    """Feature importance bar chart (top N features)."""
    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            logger.warning(f"{model_name} does not expose feature importances.")
            return

        indices = np.argsort(importances)[::-1][:top_n]
        top_features = [feature_names[i] for i in indices]
        top_values = importances[indices]

        # Normalize for display
        top_values_norm = top_values / top_values.sum()

        fig, ax = plt.subplots(figsize=(11, 8))
        fig.patch.set_facecolor(PALETTE["dark"])
        ax.set_facecolor(PALETTE["mid"])

        colors = [PALETTE["primary"] if i < 5 else PALETTE["accent"]
                  if i < 10 else PALETTE["warning"] for i in range(len(top_features))]
        bars = ax.barh(range(len(top_features)), top_values_norm[::-1],
                       color=colors[::-1], edgecolor="none", height=0.6)

        for bar, val in zip(bars, top_values_norm[::-1]):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", color=PALETTE["light"], fontsize=9)

        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features[::-1], fontsize=9)
        ax.set_xlabel("Normalized Importance", color=PALETTE["light"])
        ax.set_title(f"Top {top_n} Feature Importances â€” {model_name}",
                     color=PALETTE["light"], fontsize=14, fontweight="bold")

        legend_patches = [
            mpatches.Patch(color=PALETTE["primary"], label="Top 5"),
            mpatches.Patch(color=PALETTE["accent"], label="Top 6â€“10"),
            mpatches.Patch(color=PALETTE["warning"], label="Top 11â€“20"),
        ]
        ax.legend(handles=legend_patches, facecolor=PALETTE["mid"],
                  labelcolor=PALETTE["light"], loc="lower right")
        _apply_dark_style(ax, fig)
        plt.tight_layout()
        _save(fig, "feature_importance.png")

    except Exception as e:
        logger.error(f"Feature importance plot failed: {e}")


def plot_shap_summary(
    model: Any,
    X_test: pd.DataFrame,
    model_name: str,
    max_display: int = 15,
) -> None:
    """SHAP beeswarm summary plot (global explainability)."""
    try:
        import shap

        logger.info("Computing SHAP values (this may take a moment) â€¦")
        if model_name in ["Random Forest", "XGBoost"]:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
            # For binary classification, TreeExplainer may return list [neg, pos]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
        else:
            explainer = shap.LinearExplainer(model, X_test)
            shap_values = explainer.shap_values(X_test)

        fig, ax = plt.subplots(figsize=(11, 8))
        fig.patch.set_facecolor(PALETTE["dark"])
        plt.style.use("dark_background")

        shap.summary_plot(
            shap_values, X_test,
            max_display=max_display,
            show=False,
            plot_type="dot",
            color_bar=True,
        )
        plt.title(f"SHAP Summary Plot â€” {model_name}",
                  color=PALETTE["light"], fontsize=14, fontweight="bold", pad=15)
        plt.gcf().patch.set_facecolor(PALETTE["dark"])
        plt.tight_layout()
        _save(plt.gcf(), "shap_summary.png")

        logger.info("SHAP summary plot saved âœ“")
    except ImportError:
        logger.warning("SHAP not installed â€” skipping SHAP summary plot.")
    except Exception as e:
        logger.error(f"SHAP plot failed: {e}")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 4. Business Impact Analysis
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compute_business_impact(
    model: Any,
    df_preprocessed: pd.DataFrame,
    df_raw: pd.DataFrame,
    target_col: str = "Churn",
) -> Dict[str, Any]:
    """
    Calculate business impact metrics from model predictions.

    Returns
    -------
    dict with: n_predicted_churn, revenue_at_risk, avg_monthly_revenue_at_risk,
               churn_rate_by_contract, churn_rate_by_payment
    """
    feature_cols = [c for c in df_preprocessed.columns if c != target_col]
    y_pred_proba = model.predict_proba(df_preprocessed[feature_cols])[:, 1]
    y_pred = (y_pred_proba >= 0.5).astype(int)

    n_total = len(df_raw)
    n_churn = int(y_pred.sum())
    churn_rate_overall = n_churn / n_total

    # Revenue at risk â€” use MonthlyCharges from raw df aligned by index
    monthly_charges = df_raw["MonthlyCharges"].values[:len(y_pred)]
    revenue_at_risk = float((y_pred * monthly_charges).sum())
    avg_monthly_revenue_hr = float(monthly_charges[y_pred == 1].mean()) if n_churn > 0 else 0.0

    # Churn rate by contract type
    contract_col = "Contract" if "Contract" in df_raw.columns else None
    churn_by_contract = {}
    if contract_col:
        temp = df_raw[[contract_col]].copy().iloc[:len(y_pred)]
        temp["predicted_churn"] = y_pred
        churn_by_contract = (
            temp.groupby(contract_col)["predicted_churn"].mean() * 100
        ).round(1).to_dict()

    # Churn rate by payment method
    pay_col = "PaymentMethod" if "PaymentMethod" in df_raw.columns else None
    churn_by_payment = {}
    if pay_col:
        temp2 = df_raw[[pay_col]].copy().iloc[:len(y_pred)]
        temp2["predicted_churn"] = y_pred
        churn_by_payment = (
            temp2.groupby(pay_col)["predicted_churn"].mean() * 100
        ).round(1).to_dict()

    # Risk tiers
    risk_tiers = pd.cut(
        y_pred_proba,
        bins=[0, 0.33, 0.66, 1.0],
        labels=["Low", "Medium", "High"],
    ).value_counts().to_dict()

    impact = {
        "n_total_customers": n_total,
        "n_predicted_churn": n_churn,
        "overall_churn_rate_pct": round(churn_rate_overall * 100, 2),
        "monthly_revenue_at_risk_usd": round(revenue_at_risk, 2),
        "annual_revenue_at_risk_usd": round(revenue_at_risk * 12, 2),
        "avg_monthly_revenue_at_risk_per_churner": round(avg_monthly_revenue_hr, 2),
        "churn_rate_by_contract_pct": churn_by_contract,
        "churn_rate_by_payment_pct": churn_by_payment,
        "risk_tier_counts": {str(k): int(v) for k, v in risk_tiers.items()},
    }

    logger.info(f"Business Impact â€” Predicted Churn: {n_churn} | "
                f"Monthly Revenue at Risk: ${revenue_at_risk:,.0f}")
    return impact


def plot_revenue_at_risk(impact: Dict[str, Any]) -> None:
    """Revenue at risk by contract type bar chart."""
    churn_by_contract = impact.get("churn_rate_by_contract_pct", {})
    if not churn_by_contract:
        return

    contracts = list(churn_by_contract.keys())
    rates = list(churn_by_contract.values())

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(PALETTE["dark"])
    fig.suptitle("Business Impact â€” Revenue at Risk", color=PALETTE["light"],
                 fontsize=15, fontweight="bold")

    # Churn rate by contract
    ax = axes[0]
    ax.set_facecolor(PALETTE["mid"])
    colors = [PALETTE["churn_yes"], PALETTE["warning"], PALETTE["accent"]]
    bars = ax.bar(contracts, rates, color=colors[:len(contracts)], edgecolor="none", width=0.5)
    for bar, val in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.1f}%", ha="center", color=PALETTE["light"], fontweight="bold")
    ax.set_ylabel("Predicted Churn Rate (%)", color=PALETTE["light"])
    ax.set_title("Churn Rate by Contract", color=PALETTE["light"])
    _apply_dark_style(ax, fig)

    # Revenue at risk summary
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["mid"])
    metrics_labels = ["Monthly\nRevenue at Risk", "Annual\nRevenue at Risk"]
    metrics_values = [
        impact["monthly_revenue_at_risk_usd"],
        impact["annual_revenue_at_risk_usd"],
    ]
    colors2 = [PALETTE["churn_yes"], PALETTE["secondary"]]
    bars2 = ax2.bar(metrics_labels, metrics_values, color=colors2, edgecolor="none", width=0.4)
    for bar, val in zip(bars2, metrics_values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 0.5,
                 f"${val:,.0f}", ha="center", va="center",
                 color="white", fontsize=13, fontweight="bold")
    ax2.set_ylabel("USD ($)", color=PALETTE["light"])
    ax2.set_title("Revenue at Risk Projection", color=PALETTE["light"])
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    _apply_dark_style(ax2, fig)

    plt.tight_layout()
    _save(fig, "revenue_at_risk.png")


def plot_churn_risk_distribution(
    model: Any,
    df_preprocessed: pd.DataFrame,
    target_col: str = "Churn",
) -> None:
    """Churn probability distribution by risk tier."""
    feature_cols = [c for c in df_preprocessed.columns if c != target_col]
    y_prob = model.predict_proba(df_preprocessed[feature_cols])[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(PALETTE["dark"])
    fig.suptitle("Churn Risk Distribution", color=PALETTE["light"],
                 fontsize=15, fontweight="bold")

    # Histogram of churn probabilities
    ax = axes[0]
    ax.set_facecolor(PALETTE["mid"])
    ax.hist(y_prob, bins=40, color=PALETTE["primary"], edgecolor="none", alpha=0.8)
    ax.axvline(x=0.33, color=PALETTE["accent"], linestyle="--", linewidth=1.5, label="Low/Med boundary")
    ax.axvline(x=0.66, color=PALETTE["warning"], linestyle="--", linewidth=1.5, label="Med/High boundary")
    ax.set_xlabel("Churn Probability", color=PALETTE["light"])
    ax.set_ylabel("# Customers", color=PALETTE["light"])
    ax.set_title("Churn Probability Distribution", color=PALETTE["light"])
    ax.legend(facecolor=PALETTE["mid"], labelcolor=PALETTE["light"])
    _apply_dark_style(ax, fig)

    # Risk tier pie chart
    ax2 = axes[1]
    ax2.set_facecolor(PALETTE["mid"])
    risk_tiers = pd.cut(y_prob, bins=[0, 0.33, 0.66, 1.0], labels=["Low", "Medium", "High"])
    tier_counts = risk_tiers.value_counts()
    pie_colors = [PALETTE["accent"], PALETTE["warning"], PALETTE["churn_yes"]]
    wedges, texts, autotexts = ax2.pie(
        tier_counts.values,
        labels=[f"{k}\n({v:,})" for k, v in tier_counts.items()],
        colors=pie_colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"color": PALETTE["light"], "fontsize": 11},
        wedgeprops={"edgecolor": PALETTE["dark"], "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontweight("bold")
        at.set_color(PALETTE["dark"])
    ax2.set_title("Customer Risk Segmentation", color=PALETTE["light"])
    fig.patch.set_facecolor(PALETTE["dark"])

    plt.tight_layout()
    _save(fig, "churn_risk_distribution.png")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 5. Full Evaluation Runner
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def run_full_evaluation(
    best_model: Any,
    trained_models: Dict[str, Any],
    best_model_name: str,
    df_preprocessed: pd.DataFrame,
    df_raw: pd.DataFrame,
    target_col: str = "Churn",
) -> Dict[str, Any]:
    """
    Run all evaluation, plotting, and business impact analysis.

    Parameters
    ----------
    best_model      : best trained model
    trained_models  : dict of all model objects
    best_model_name : str
    df_preprocessed : scaled + encoded DataFrame
    df_raw          : original data (for business impact)
    target_col      : str

    Returns
    -------
    impact : dict of business impact metrics
    """
    feature_cols = [c for c in df_preprocessed.columns if c != target_col]
    X = df_preprocessed[feature_cols]
    y = df_preprocessed[target_col]

    # Test split (same seed as training)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Confusion matrices for all models
    for name, model in trained_models.items():
        plot_confusion_matrix(model, X_test, y_test, name)

    # ROC + PR curve comparisons
    plot_roc_curve_comparison(trained_models, X_test, y_test)
    plot_pr_curve_comparison(trained_models, X_test, y_test)

    # Feature importance (best model)
    plot_feature_importance(best_model, list(X.columns), best_model_name)

    # SHAP summary (best model, subset for speed)
    shap_sample = X_test.sample(min(200, len(X_test)), random_state=42)
    plot_shap_summary(best_model, shap_sample, best_model_name)

    # Business impact
    impact = compute_business_impact(best_model, df_preprocessed, df_raw, target_col)
    plot_revenue_at_risk(impact)
    plot_churn_risk_distribution(best_model, df_preprocessed, target_col)

    logger.info("Full evaluation pipeline complete âœ“")
    return impact


