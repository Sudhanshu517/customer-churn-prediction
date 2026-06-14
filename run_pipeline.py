"""
run_pipeline.py
===============
End-to-end CLI runner for the Customer Churn Prediction System.

Usage:
  python run_pipeline.py                  # Full pipeline
  python run_pipeline.py --skip-eda       # Skip EDA plots
  python run_pipeline.py --model-only     # Skip EDA + business impact
  python run_pipeline.py --no-smote       # Disable SMOTE
  python run_pipeline.py --n-iter 10      # Fewer tuning iterations (faster)
"""

import argparse
import logging
import os
import sys
import time

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("outputs/pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger(__name__)

DATA_PATH = "data/telco_customer_churn.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Customer Churn Prediction — Full ML Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-path", default=DATA_PATH,
                        help="Path to the IBM Telco Churn CSV dataset")
    parser.add_argument("--skip-eda", action="store_true",
                        help="Skip EDA plot generation")
    parser.add_argument("--model-only", action="store_true",
                        help="Run only model training (skip EDA and business impact)")
    parser.add_argument("--no-smote", action="store_true",
                        help="Disable SMOTE oversampling")
    parser.add_argument("--n-iter", type=int, default=20,
                        help="Number of RandomizedSearchCV iterations")
    parser.add_argument("--cv", type=int, default=5,
                        help="Number of cross-validation folds")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="Fraction of data held out for testing")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def check_data_exists(data_path: str) -> None:
    if not os.path.exists(data_path):
        logger.error(
            f"\n{'='*60}\n"
            f"  DATASET NOT FOUND: {data_path}\n"
            f"  Please place 'telco_customer_churn.csv' in the data/ directory.\n"
            f"  Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn\n"
            f"{'='*60}\n"
        )
        sys.exit(1)


def main() -> None:
    args = parse_args()
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/models", exist_ok=True)

    start_time = time.time()
    logger.info("=" * 60)
    logger.info("  Customer Churn Prediction System — Pipeline Start")
    logger.info("=" * 60)

    # ── 0. Validate data exists ─────────────────────────────────────────────
    check_data_exists(args.data_path)

    # ── 1. Import modules ───────────────────────────────────────────────────
    from src.preprocess import preprocess_pipeline, encode_categoricals, scale_numericals
    from src.feature_engineering import engineer_features
    from src.train import train_all_models
    from src.evaluate import generate_eda_plots, run_full_evaluation

    # ── 2. Preprocessing ────────────────────────────────────────────────────
    logger.info("\n[STEP 1/5] Data Preprocessing ...")
    df_clean, outlier_info = preprocess_pipeline(args.data_path)
    logger.info(f"Cleaned dataset shape: {df_clean.shape}")

    # ── 3. Feature Engineering ─────────────────────────────────────────────
    logger.info("\n[STEP 2/5] Feature Engineering ...")

    # Store raw (pre-OHE) for EDA and business impact
    df_raw_for_eda = df_clean.copy()
    df_clean = engineer_features(df_clean)

    # ── 4. EDA Plots ────────────────────────────────────────────────────────
    if not args.skip_eda and not args.model_only:
        logger.info("\n[STEP 3/5] Generating EDA Plots ...")
        generate_eda_plots(df_raw_for_eda)
    else:
        logger.info("\n[STEP 3/5] EDA plots — SKIPPED")

    # ── 5. Encode + Scale ───────────────────────────────────────────────────
    logger.info("\n[STEP 4/5] Encoding categoricals and scaling numericals ...")
    df_encoded = encode_categoricals(df_clean)
    df_final, scaler = scale_numericals(
        df_encoded,
        fit=True,
        scaler_path="outputs/models/scaler.pkl",
    )
    logger.info(f"Final feature matrix: {df_final.shape}")

    # ── 6. Model Training ───────────────────────────────────────────────────
    logger.info("\n[STEP 5/5] Model Training + Hyperparameter Tuning ...")
    use_smote = not args.no_smote
    best_model, comparison_df, trained_models, tuning_results = train_all_models(
        df=df_final,
        target_col="Churn",
        use_smote=use_smote,
        n_iter=args.n_iter,
        cv=args.cv,
        random_state=args.random_state,
    )

    # Load best model name from artifact
    import joblib
    artifact = joblib.load("outputs/models/best_model.pkl")
    best_model_name = artifact["model_name"]

    # ── 7. Evaluation + Explainability + Business Impact ────────────────────
    if not args.model_only:
        logger.info("\n[BONUS] Running Evaluation, SHAP, and Business Impact Analysis ...")
        impact = run_full_evaluation(
            best_model=best_model,
            trained_models=trained_models,
            best_model_name=best_model_name,
            df_preprocessed=df_final,
            df_raw=df_raw_for_eda,
            target_col="Churn",
        )

        logger.info(
            f"\n{'='*60}\n"
            f"  BUSINESS IMPACT SUMMARY\n"
            f"  Predicted Churners     : {impact['n_predicted_churn']:,}\n"
            f"  Overall Churn Rate     : {impact['overall_churn_rate_pct']:.1f}%\n"
            f"  Monthly Revenue at Risk: ${impact['monthly_revenue_at_risk_usd']:,.0f}\n"
            f"  Annual Revenue at Risk : ${impact['annual_revenue_at_risk_usd']:,.0f}\n"
            f"{'='*60}\n"
        )
    else:
        logger.info("[Evaluation / Business Impact — SKIPPED (--model-only)]")

    # ── 8. Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    logger.info(
        f"\n{'='*60}\n"
        f"  PIPELINE COMPLETE in {elapsed:.1f}s\n"
        f"\n"
        f"  Best Model  : {best_model_name}\n"
        f"\n"
        f"  Model Metrics:\n"
        f"{comparison_df[['Accuracy','Precision','Recall','F1','ROC_AUC','PR_AUC']].to_string()}\n"
        f"\n"
        f"  Artifacts saved to outputs/\n"
        f"{'='*60}\n"
    )
    logger.info("Run the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()

