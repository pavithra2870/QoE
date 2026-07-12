"""
Model training script.

Usage
─────
python scripts/train_models.py
python scripts/train_models.py --data data/generated/qoe_dataset.parquet
python scripts/train_models.py --epochs 100 --no-shap
"""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.helpers import setup_logging
setup_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train QoE + Churn models")
    parser.add_argument("--data",    type=str,  default=None,   help="Dataset path")
    parser.add_argument("--epochs",  type=int,  default=None,   help="Training epochs override")
    parser.add_argument("--no-shap", action="store_true",       help="Skip SHAP computation")
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────────
    from src.utils.helpers import load_dataset
    logger.info("Loading dataset...")
    df = load_dataset(args.data)
    logger.info(f"Loaded {len(df):,} sessions from {df['user_id'].nunique():,} users.")

    # ── Train models ──────────────────────────────────────────────────────
    from src.models.trainer import ModelTrainer
    from config import NUM_EPOCHS, MODELS_DIR

    trainer = ModelTrainer(save_dir=MODELS_DIR)

    if args.epochs:
        import config
        config.NUM_EPOCHS = args.epochs

    logger.info("Starting model training pipeline...")
    metrics = trainer.train(df, verbose=True)

    logger.info("\n── Final Metrics ──────────────────────────────────")
    for model_name, m in metrics.items():
        logger.info(f"  {model_name}: {m}")

    # ── Generate + save predictions ────────────────────────────────────────
    logger.info("Generating predictions on full dataset...")
    df_pred = trainer.generate_predictions(df)
    df_pred.to_parquet(MODELS_DIR / "predictions.parquet", index=False)
    logger.info(f"Predictions saved → {MODELS_DIR / 'predictions.parquet'}")

    # ── SHAP explainability ────────────────────────────────────────────────
    if not args.no_shap:
        logger.info("Computing SHAP values...")
        from src.features.engineering import run_feature_pipeline
        from src.explainability.shap_explainer import build_and_save_explainers

        df_eng, _, _ = run_feature_pipeline(df, fit_scaler=False, scaler=trainer.scaler)
        build_and_save_explainers(df_eng, trainer.feature_cols)
        logger.info("SHAP explainers saved.")

    logger.info("\n✓ Training pipeline complete.")
    logger.info(f"  All artifacts saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
