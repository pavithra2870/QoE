"""
Data generation script.

Usage
─────
# Synthetic only (always works):
python scripts/generate_data.py

# Try Ollama first, fallback to synthetic:
python scripts/generate_data.py --use-ollama

# Custom size:
python scripts/generate_data.py --users 200 --days 30
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.helpers import setup_logging

setup_logging()

import logging
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QoE dataset")
    parser.add_argument("--users",      type=int,  default=None,  help="Number of users")
    parser.add_argument("--days",       type=int,  default=None,  help="Simulation days")
    parser.add_argument("--use-ollama", action="store_true",       help="Use Ollama if available")
    parser.add_argument("--out",        type=str,  default=None,  help="Output directory")
    args = parser.parse_args()

    from config import NUM_USERS, SIM_DAYS
    num_users = args.users or NUM_USERS
    sim_days  = args.days  or SIM_DAYS

    logger.info(f"Generating dataset: {num_users} users × {sim_days} days")

    if args.use_ollama:
        from src.data_generation.ollama_pipeline import OllamaPipeline
        pipeline = OllamaPipeline()
        if pipeline.is_available():
            logger.info("Ollama available — using multi-model pipeline")
            df = pipeline.generate(num_users=num_users, sim_days=sim_days)
        else:
            logger.warning("Ollama not available — falling back to synthetic generator")
            from src.data_generation.synthetic_generator import generate_and_save
            df = generate_and_save(out_dir=args.out, num_users=num_users, sim_days=sim_days)
            return
    else:
        from src.data_generation.synthetic_generator import generate_and_save
        df = generate_and_save(out_dir=args.out, num_users=num_users, sim_days=sim_days)
        return

    # Save Ollama-generated data
    from pathlib import Path as P
    from config import GENERATED_DIR, SAMPLE_DIR

    out_dir = P(args.out) if args.out else GENERATED_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df.to_parquet(out_dir / "qoe_dataset.parquet", index=False)
    df.to_csv(out_dir / "qoe_dataset.csv", index=False)

    sample_users = df["user_id"].unique()[:100]
    df[df["user_id"].isin(sample_users)].to_parquet(
        SAMPLE_DIR / "sample_dataset.parquet", index=False
    )

    logger.info(f"Dataset saved → {out_dir}")
    logger.info(f"Rows: {len(df):,}  |  Users: {df['user_id'].nunique():,}")
    logger.info(f"Churn rate: {df['churn_label'].mean():.1%}")
    logger.info(f"Avg QoE:    {df['qoe_score'].mean():.2f}")


if __name__ == "__main__":
    main()
