"""Shared utility functions used across the project."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the generated dataset (parquet preferred, csv fallback)."""
    from config import GENERATED_DIR, SAMPLE_DIR

    candidates = []
    if path:
        candidates.append(Path(path))
    candidates += [
        GENERATED_DIR / "qoe_dataset.parquet",
        GENERATED_DIR / "qoe_dataset.csv",
        SAMPLE_DIR    / "sample_dataset.parquet",
        SAMPLE_DIR    / "sample_dataset.csv",
    ]
    for p in candidates:
        if p.exists():
            if p.suffix == ".parquet":
                df = pd.read_parquet(p)
            else:
                df = pd.read_csv(p)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
    raise FileNotFoundError(
        "No dataset found. Run `python scripts/generate_data.py` first."
    )


def churn_risk_label(prob: float) -> str:
    from config import CHURN_HIGH_RISK, CHURN_MEDIUM_RISK
    if prob >= CHURN_HIGH_RISK:
        return "High"
    elif prob >= CHURN_MEDIUM_RISK:
        return "Medium"
    return "Low"


def qoe_class_color(cls: str) -> str:
    return {"good": "#22c55e", "medium": "#f59e0b", "poor": "#ef4444"}.get(cls, "#6b7280")


def risk_color(risk: str) -> str:
    return {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}.get(risk, "#6b7280")


def format_delta(val: float, unit: str = "", positive_good: bool = True) -> str:
    """Format a numeric delta with ↑/↓ indicator."""
    sign = "↑" if val >= 0 else "↓"
    color_positive = "good" if positive_good else "poor"
    color_negative = "poor" if positive_good else "good"
    color = color_positive if val >= 0 else color_negative
    return f"{sign} {abs(val):.2f}{unit}"


def moving_average(series: pd.Series, window: int = 7) -> pd.Series:
    return series.rolling(window, min_periods=1).mean()


def detect_anomalies_zscore(series: pd.Series, threshold: float = 2.5) -> pd.Series:
    """Return boolean mask of anomalous values (|z| > threshold)."""
    z = (series - series.mean()) / series.std(ddof=0)
    return z.abs() > threshold


def summarise_dataset(df: pd.DataFrame) -> dict:
    """Quick stats summary used by the dashboard."""
    return {
        "total_sessions":   len(df),
        "total_users":      df["user_id"].nunique(),
        "avg_qoe":          round(df["qoe_score"].mean(), 2),
        "churn_rate":       round(df["churn_label"].mean() * 100, 1),
        "pct_high_churn":   round((df["churn_probability"] >= 0.65).mean() * 100, 1),
        "pct_poor_qoe":     round((df["qoe_class"] == "poor").mean() * 100, 1),
        "avg_latency":      round(df["latency"].mean(), 1),
        "avg_throughput":   round(df["throughput"].mean(), 1),
        "avg_packet_loss":  round(df["packet_loss"].mean(), 3),
    }
