"""
Full end-to-end pipeline: generate → train → launch dashboard.

Usage
─────
python scripts/run_pipeline.py                    # full run
python scripts/run_pipeline.py --skip-generate    # use existing data
python scripts/run_pipeline.py --skip-train       # use existing models
python scripts/run_pipeline.py --dashboard-only   # just launch the UI
python scripts/run_pipeline.py --users 200 --days 30 --use-ollama
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def banner(text: str) -> None:
    line = "─" * 56
    print(f"\n{line}")
    print(f"  {text}")
    print(line)


def run_step(cmd: list[str], step_name: str) -> int:
    banner(step_name)
    result = subprocess.run(cmd, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"\n✗ Step failed: {step_name}  (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"✓ {step_name} complete")
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description="Full QoE pipeline")
    parser.add_argument("--skip-generate",  action="store_true")
    parser.add_argument("--skip-train",     action="store_true")
    parser.add_argument("--dashboard-only", action="store_true")
    parser.add_argument("--use-ollama",     action="store_true")
    parser.add_argument("--users",  type=int, default=None)
    parser.add_argument("--days",   type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-shap", action="store_true")
    args = parser.parse_args()

    python = sys.executable

    print("\n" + "═" * 58)
    print("  Network QoE Prediction & Churn Prevention System")
    print("  Production Pipeline")
    print("═" * 58)

    if args.dashboard_only:
        args.skip_generate = True
        args.skip_train    = True

    # ── Step 1: Generate data ─────────────────────────────────────────────
    if not args.skip_generate:
        gen_cmd = [python, "scripts/generate_data.py"]
        if args.use_ollama: gen_cmd.append("--use-ollama")
        if args.users:      gen_cmd += ["--users", str(args.users)]
        if args.days:       gen_cmd += ["--days",  str(args.days)]
        run_step(gen_cmd, "Step 1 / 3 — Data Generation")
    else:
        print("\n⤷ Skipping data generation (--skip-generate)")

    # ── Step 2: Train models ──────────────────────────────────────────────
    if not args.skip_train:
        train_cmd = [python, "scripts/train_models.py"]
        if args.epochs:  train_cmd += ["--epochs", str(args.epochs)]
        if args.no_shap: train_cmd.append("--no-shap")
        run_step(train_cmd, "Step 2 / 3 — Model Training")
    else:
        print("\n⤷ Skipping model training (--skip-train)")

    # ── Step 3: Launch dashboard ──────────────────────────────────────────
    banner("Step 3 / 3 — Launching Dashboard")
    print("\n  Opening browser at http://localhost:8501")
    print("  Press Ctrl+C to stop.\n")

    subprocess.run([
        python, "-m", "streamlit", "run",
        "dashboard/app.py",
        "--server.headless", "true",
        "--server.port", "8501",
        "--theme.base", "dark",
    ], cwd=str(ROOT))


if __name__ == "__main__":
    main()
