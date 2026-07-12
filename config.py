"""
Central configuration for the Network QoE Prediction and Churn Prevention System.
All tunable parameters live here — never hardcode values in modules.
"""
from pathlib import Path

# ── Directory layout ─────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "data"
GENERATED_DIR   = DATA_DIR / "generated"
SAMPLE_DIR      = DATA_DIR / "sample"
MODELS_DIR      = BASE_DIR / "models" / "saved"
REPORTS_DIR     = BASE_DIR / "reports"

for _d in (GENERATED_DIR, SAMPLE_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Ollama ────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TIMEOUT  = 500       # seconds per request
OLLAMA_MODELS = {
    "network":   "llama3.2:latest",     # Model 1 – raw QoS / app metrics
    "behavior":  "llama3.2:latest",    # Model 2 – user behaviour patterns
    "labels":    "llama3.2:latest",     # Model 3 – QoE score + churn labels
}
OLLAMA_BATCH_SIZE = 10         # sessions per LLM call

# ── Synthetic dataset ─────────────────────────────────────────────────────────
NUM_USERS              = 500
SIM_DAYS               = 45
MIN_SESSIONS_PER_DAY   = 1
MAX_SESSIONS_PER_DAY   = 8
RANDOM_SEED            = 42

# User profile mix (must sum to 1.0)
USER_PROFILE_WEIGHTS = {
    "normal":          0.30,
    "gradual_degrade": 0.25,
    "sudden_failure":  0.15,
    "silent_churn":    0.20,
    "premium":         0.10,
}

# ── Feature engineering ───────────────────────────────────────────────────────
ROLLING_WINDOWS   = [3, 7, 14]   # days for rolling averages
SEQUENCE_LEN      = 10            # sessions fed into LSTM

# ── Model – shared ────────────────────────────────────────────────────────────
BATCH_SIZE    = 64
NUM_EPOCHS    = 60
LEARNING_RATE = 1e-3
VAL_SPLIT     = 0.15
TEST_SPLIT    = 0.10
EARLY_STOP_PATIENCE = 8

# ── LSTM ──────────────────────────────────────────────────────────────────────
LSTM_HIDDEN   = 128
LSTM_LAYERS   = 2
LSTM_DROPOUT  = 0.25
ATTENTION_HEADS = 4

# ── XGBoost ───────────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":      500,
    "max_depth":         6,
    "learning_rate":     0.05,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "min_child_weight":  3,
    "gamma":             0.1,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "use_label_encoder": False,
    "eval_metric":       "logloss",
    "random_state":      RANDOM_SEED,
    "n_jobs":            -1,
}

# ── SHAP ──────────────────────────────────────────────────────────────────────
SHAP_BACKGROUND_SAMPLES = 100
SHAP_EXPLAIN_SAMPLES    = 500

# ── QoE thresholds ────────────────────────────────────────────────────────────
QOE_GOOD_THRESHOLD   = 3.5
QOE_MEDIUM_THRESHOLD = 2.5
CHURN_HIGH_RISK      = 0.65
CHURN_MEDIUM_RISK    = 0.35

# ── Network feature ranges (realistic telecom values) ─────────────────────────
FEATURE_RANGES = {
    "latency":            (5,   350),   # ms
    "jitter":             (1,   80),    # ms
    "packet_loss":        (0.0, 15.0),  # %
    "throughput":         (0.5, 250),   # Mbps
    "retransmission_rate":(0.0, 0.20),
    "rsrp":               (-140, -44),  # dBm
    "rsrq":               (-20,  -3),   # dB
    "sinr":               (-10,  40),   # dB
    "video_startup_delay":(0.1, 12.0),  # s
    "buffering_ratio":    (0.0, 0.40),
    "rebuffer_count":     (0,   20),
    "bitrate":            (0.3, 50.0),  # Mbps
    "page_load_time":     (0.2, 15.0),  # s
    "ttfb":               (0.05, 3.0),  # s
    "session_duration":   (1,   180),   # minutes
    "retries_count":      (0,   10),
}
