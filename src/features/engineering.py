"""
Feature engineering pipeline.

Produces temporal, behavioural, and derived features on top of raw session data.
All transformations are stateless and reproducible — no data leakage.
"""

from __future__ import annotations

import warnings
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import ROLLING_WINDOWS, SEQUENCE_LEN
from src.data_generation.schema import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, LABEL_COLS,
)

warnings.filterwarnings("ignore")


# ── Rolling / temporal features ───────────────────────────────────────────────

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-user rolling statistics (sorted by timestamp)."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["user_id", "timestamp"])

    roll_targets = ["latency", "throughput", "packet_loss", "buffering_ratio",
                    "qoe_score", "session_duration"]

    for col in roll_targets:
        for w in ROLLING_WINDOWS:
            df[f"{col}_roll{w}"] = (
                df.groupby("user_id")[col]
                  .transform(lambda x: x.rolling(w, min_periods=1).mean())
            )
            df[f"{col}_rollstd{w}"] = (
                df.groupby("user_id")[col]
                  .transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
            )

    return df


def add_qoe_trend_slope(df: pd.DataFrame) -> pd.DataFrame:
    """Linear regression slope of QoE over the last 7 sessions (per user)."""
    df = df.copy()

    def slope_7(series: pd.Series) -> pd.Series:
        out = np.zeros(len(series))
        arr = series.values
        for i in range(len(arr)):
            window = arr[max(0, i - 6): i + 1]
            if len(window) > 1:
                x = np.arange(len(window), dtype=float)
                out[i] = np.polyfit(x, window, 1)[0]
        return pd.Series(out, index=series.index)

    df["qoe_trend_slope"] = df.groupby("user_id")["qoe_score"].transform(slope_7)
    return df


def add_usage_decay_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Detect session frequency drops and usage decay intensity."""
    df = df.copy()
    df = df.sort_values(["user_id", "timestamp"])

    # Per-day session count
    daily_counts = (
        df.groupby(["user_id", "day"])["session_id"]
          .count()
          .reset_index(name="daily_count")
    )
    df = df.merge(daily_counts, on=["user_id", "day"], how="left")

    # 3-day rolling mean of daily_count per user
    daily_counts["count_roll3"] = (
        daily_counts.groupby("user_id")["daily_count"]
                    .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    df = df.merge(
        daily_counts[["user_id", "day", "count_roll3"]],
        on=["user_id", "day"], how="left",
    )

    # Decay ratio: ratio of recent sessions to historical average
    user_mean_count = (
        df.groupby("user_id")["daily_count"].transform("mean").clip(lower=1)
    )
    df["session_decay_ratio"] = (df["count_roll3"] / user_mean_count).clip(0, 2)

    # Session drop flag
    df["session_drop_flag"] = (df["session_decay_ratio"] < 0.5).astype(int)

    return df


def add_churn_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Cumulative churn signals: consecutive abandonment streak, trend risk."""
    df = df.copy()
    df = df.sort_values(["user_id", "timestamp"])

    df["abandon_streak"] = (
        df.groupby("user_id")["abandonment_flag"]
          .transform(lambda x: x.groupby((x != x.shift()).cumsum()).cumcount() + 1)
          * df["abandonment_flag"]
    )

    df["qoe_below_threshold"] = (df["qoe_score"] < 2.5).astype(int)
    df["qoe_poor_streak"] = (
        df.groupby("user_id")["qoe_below_threshold"]
          .transform(lambda x: x.groupby((x != x.shift()).cumsum()).cumcount() + 1)
          * df["qoe_below_threshold"]
    )

    return df


def add_session_interval_features(df: pd.DataFrame) -> pd.DataFrame:
    """Inter-session time statistics as churn predictors."""
    df = df.copy()
    df = df.sort_values(["user_id", "timestamp"])

    df["time_between_sessions_roll7"] = (
        df.groupby("user_id")["time_between_sessions"]
          .transform(lambda x: x.rolling(7, min_periods=1).mean())
    )
    df["time_between_sessions_change"] = (
        df.groupby("user_id")["time_between_sessions"]
          .transform(lambda x: x.pct_change().fillna(0).clip(-5, 5))
    )

    return df


# ── Encoding ──────────────────────────────────────────────────────────────────

def encode_categoricals(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Label-encode categorical columns; return df and encoder map."""
    df = df.copy()
    encoders: dict = {}
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    return df, encoders


def scale_numerics(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    fit: bool = True,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Z-score normalise numeric feature columns."""
    df = df.copy()
    num_cols = [c for c in df.columns if c not in LABEL_COLS + ["user_id", "session_id",
                                                                  "timestamp", "day",
                                                                  "user_profile"]]
    num_cols = [c for c in num_cols if pd.api.types.is_numeric_dtype(df[c])]

    if scaler is None:
        scaler = StandardScaler()
    if fit:
        df[num_cols] = scaler.fit_transform(df[num_cols])
    else:
        df[num_cols] = scaler.transform(df[num_cols])

    return df, scaler


# ── Sequence builder ──────────────────────────────────────────────────────────

def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_qoe: str = "qoe_score",
    target_churn: str = "churn_probability",
    seq_len: int = SEQUENCE_LEN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build overlapping sequences per user for LSTM input.

    Returns
    -------
    X      : (N, seq_len, features)
    y_qoe  : (N,) continuous
    y_churn: (N,) continuous 0-1
    """
    X_list, y_qoe_list, y_churn_list = [], [], []

    for _, user_df in df.groupby("user_id"):
        user_df = user_df.sort_values("timestamp")
        feats   = user_df[feature_cols].values
        qoe_arr = user_df[target_qoe].values
        churn_arr = user_df[target_churn].values

        for i in range(len(feats) - seq_len):
            X_list.append(feats[i: i + seq_len])
            y_qoe_list.append(qoe_arr[i + seq_len])
            y_churn_list.append(churn_arr[i + seq_len])

    if not X_list:
        raise ValueError("No sequences generated — dataset may be too small.")

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_qoe_list, dtype=np.float32),
        np.array(y_churn_list, dtype=np.float32),
    )


# ── Master pipeline ───────────────────────────────────────────────────────────

def run_feature_pipeline(
    df: pd.DataFrame,
    fit_scaler: bool = True,
    scaler: StandardScaler | None = None,
) -> Tuple[pd.DataFrame, dict, StandardScaler]:
    """
    Run the full feature engineering pipeline.

    Returns
    -------
    df_out   : fully engineered DataFrame
    encoders : dict of LabelEncoders per categorical column
    scaler   : fitted StandardScaler
    """
    df = add_rolling_features(df)
    df = add_qoe_trend_slope(df)
    df = add_usage_decay_signals(df)
    df = add_churn_signals(df)
    df = add_session_interval_features(df)
    df, encoders = encode_categoricals(df)
    df, scaler   = scale_numerics(df, scaler=scaler, fit=fit_scaler)
    return df, encoders, scaler


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return all engineered numeric columns suitable for model input."""
    skip = set(
        LABEL_COLS
        + ["user_id", "session_id", "timestamp", "user_profile",
           "session_id", "day", "region_id"]
    )
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
