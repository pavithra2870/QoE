"""
Canonical column definitions for the QoE dataset.
Every module that reads or writes data imports column lists from here.
"""
from dataclasses import dataclass, field
from typing import List

# ── Column groups ─────────────────────────────────────────────────────────────

NETWORK_QOS_COLS = [
    "latency",
    "jitter",
    "packet_loss",
    "throughput",
    "retransmission_rate",
    "rsrp",
    "rsrq",
    "sinr",
    "congestion_level",       # categorical: low / medium / high
]

APP_QOE_COLS = [
    "video_startup_delay",
    "buffering_ratio",
    "rebuffer_count",
    "bitrate",
    "page_load_time",
    "ttfb",
]

USER_BEHAVIOR_COLS = [
    "session_duration",
    "session_frequency",
    "time_between_sessions",
    "retries_count",
    "abandonment_flag",
    "usage_trend",            # categorical: increasing / stable / decreasing
]

CONTEXT_COLS = [
    "device_type",            # mobile / desktop / tablet
    "network_type",           # 4G / 5G / WiFi
    "region_id",
    "time_of_day",            # morning / afternoon / evening / night
    "plan_type",              # basic / premium
]

LABEL_COLS = [
    "qoe_score",              # continuous 1–5
    "qoe_class",              # good / medium / poor
    "churn_label",            # 0 / 1
    "churn_probability",      # 0.0–1.0
]

ID_COLS = [
    "user_id",
    "session_id",
    "timestamp",
    "day",
    "user_profile",
]

# All numeric input features (used by models)
NUMERIC_FEATURES = (
    NETWORK_QOS_COLS[:-1]     # exclude congestion_level
    + APP_QOE_COLS
    + USER_BEHAVIOR_COLS[:-2]  # exclude abandonment_flag (binary) + usage_trend
    + ["abandonment_flag"]
)

CATEGORICAL_FEATURES = [
    "congestion_level",
    "usage_trend",
    "device_type",
    "network_type",
    "time_of_day",
    "plan_type",
]

ALL_FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ALL_COLS = (
    ID_COLS
    + NETWORK_QOS_COLS
    + APP_QOE_COLS
    + USER_BEHAVIOR_COLS
    + CONTEXT_COLS
    + LABEL_COLS
)

# ── Category vocabularies ─────────────────────────────────────────────────────
CONGESTION_LEVELS = ["low", "medium", "high"]
USAGE_TRENDS      = ["increasing", "stable", "decreasing"]
DEVICE_TYPES      = ["mobile", "desktop", "tablet"]
NETWORK_TYPES     = ["4G", "5G", "WiFi"]
TIMES_OF_DAY      = ["morning", "afternoon", "evening", "night"]
PLAN_TYPES        = ["basic", "premium"]
QOE_CLASSES       = ["good", "medium", "poor"]
USER_PROFILES     = ["normal", "gradual_degrade", "sudden_failure", "silent_churn", "premium"]


@dataclass
class SessionRecord:
    """Typed representation of one session row (used for validation)."""
    user_id: str
    session_id: str
    timestamp: str
    day: int
    user_profile: str

    latency: float
    jitter: float
    packet_loss: float
    throughput: float
    retransmission_rate: float
    rsrp: float
    rsrq: float
    sinr: float
    congestion_level: str

    video_startup_delay: float
    buffering_ratio: float
    rebuffer_count: int
    bitrate: float
    page_load_time: float
    ttfb: float

    session_duration: float
    session_frequency: float
    time_between_sessions: float
    retries_count: int
    abandonment_flag: int
    usage_trend: str

    device_type: str
    network_type: str
    region_id: int
    time_of_day: str
    plan_type: str

    qoe_score: float
    qoe_class: str
    churn_label: int
    churn_probability: float
