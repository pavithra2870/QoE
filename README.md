# Network QoE Prediction & Churn Prevention System

A production-grade intelligence platform for telecom and network operators.  
Predicts **Quality of Experience (QoE)** degradation and **silent churn** before users ever complain — and explains *why*.

---

## What This System Does

| Capability | Details |
|---|---|
| **QoE Prediction** | LSTM + XGBoost predict QoE score (1–5) and class (good/medium/poor) |
| **Churn Prediction** | Sequence-based churn probability per user, updated each session |
| **Explainable AI** | SHAP values reveal *which features* drove each prediction |
| **Root Cause Analysis** | Correlational + anomaly analysis of network KPIs per day |
| **Proactive Alerts** | Trend-based forecasting with actionable intervention recommendations |
| **Premium Dashboard** | Dark glassmorphism Streamlit UI with 7 interactive sections |
| **Synthetic Data** | Realistic time-series generation via Ollama LLMs (+ mathematical fallback) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Generation Layer                     │
│  ┌──────────────────┐    ┌──────────────────────────────┐   │
│  │  Ollama Pipeline  │ or │  Synthetic Generator (AR(1)) │  │
│  │  Model 1: network │    │  5 user profiles             │  │
│  │  Model 2: behavior│    │  Correlated features         │  │
│  │  Model 3: labels  │    │  Temporal consistency        │  │
│  └──────────────────┘    └──────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│                  Feature Engineering Layer                   │
│  Rolling averages (3/7/14d) · QoE trend slope               │
│  Session decay ratio · Abandonment streaks · AR features    │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│                       Modeling Layer                         │
│  ┌────────────────┐   ┌────────────────┐                    │
│  │   QoE LSTM     │   │  Churn LSTM    │   (PyTorch)         │
│  │  BiLSTM+Attn   │   │  BiLSTM+Attn  │                    │
│  └────────────────┘   └────────────────┘                    │
│  ┌────────────────┐   ┌────────────────┐                    │
│  │  QoE XGBoost   │   │ Churn XGBoost  │   (tabular)        │
│  └────────────────┘   └────────────────┘                    │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│                  Explainability Layer (SHAP)                 │
│  TreeExplainer · Global importance · Per-user local SHAP    │
│  Root cause ranking · Churn driver attribution              │
└─────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│               Streamlit Dashboard (7 Sections)               │
│  Executive Overview · Network Health · User Behavior         │
│  Predictions · XAI Insights · Root Cause · Alerts           │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
QoE/
├── config.py                          # All configuration constants
├── requirements.txt
├── README.md
│
├── src/
│   ├── data_generation/
│   │   ├── schema.py                  # Column definitions & types
│   │   ├── synthetic_generator.py     # AR(1) + physics-based generation
│   │   └── ollama_pipeline.py         # Multi-model Ollama prompting
│   ├── features/
│   │   └── engineering.py             # Rolling stats, slopes, decay signals
│   ├── models/
│   │   ├── lstm_model.py              # PyTorch LSTM + Attention
│   │   ├── xgboost_model.py           # XGBoost Q&C models
│   │   └── trainer.py                 # Training orchestration
│   ├── explainability/
│   │   └── shap_explainer.py          # SHAP global + local explanations
│   └── utils/
│       └── helpers.py                 # Shared utilities
│
├── dashboard/
│   ├── app.py                         # Main Streamlit app entry point
│   ├── components/
│   │   ├── executive_overview.py      # Section 1 — KPIs + trends
│   │   ├── network_health.py          # Section 2 — Heatmaps + congestion
│   │   ├── user_behavior.py           # Section 3 — Session + decay
│   │   ├── predictions.py             # Section 4 — Model outputs + user drill-down
│   │   ├── xai_panel.py               # Section 5 — SHAP visualisations
│   │   ├── root_cause.py              # Section 6 — Anomaly + correlation
│   │   └── alerts.py                  # Section 7 — Forecast + recommendations
│   └── styles/
│       └── theme.py                   # CSS + Plotly theme constants
│
├── scripts/
│   ├── generate_data.py               # Data generation entry point
│   ├── train_models.py                # Model training entry point
│   └── run_pipeline.py                # Full pipeline orchestrator
│
├── data/
│   ├── generated/                     # Full generated dataset (parquet + csv)
│   └── sample/                        # 100-user sample for quick testing
│
└── models/saved/                      # Trained model artifacts
```

---

## Setup

### 1. Prerequisites

- Python 3.10 or 3.11
- (Optional) [Ollama](https://ollama.ai) for LLM-enhanced data generation

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU-accelerated LSTM training (optional):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 3. (Optional) Install Ollama models

```bash
# Install Ollama: https://ollama.ai/download
ollama pull llama3
ollama pull mistral
```

---

## Quick Start

### Option A — Full pipeline (one command)

```bash
python scripts/run_pipeline.py
```

This will:
1. Generate 500-user × 45-day synthetic dataset
2. Train QoE LSTM, Churn LSTM, QoE XGBoost, Churn XGBoost
3. Compute SHAP values
4. Launch the Streamlit dashboard at `http://localhost:8501`

### Option B — Step by step

```bash
# Step 1: Generate data
python scripts/generate_data.py

# Step 1 (with Ollama):
python scripts/generate_data.py --use-ollama

# Step 2: Train models
python scripts/train_models.py

# Step 3: Open dashboard
streamlit run dashboard/app.py
```

### Option C — Custom parameters

```bash
# Small run for testing
python scripts/run_pipeline.py --users 100 --days 20 --epochs 20 --no-shap

# Large production run with Ollama
python scripts/run_pipeline.py --users 2000 --days 60 --use-ollama

# Dashboard only (skip generate + train)
python scripts/run_pipeline.py --dashboard-only
```

---

## Configuration

All tunable parameters are in [config.py](config.py):

| Parameter | Default | Description |
|---|---|---|
| `NUM_USERS` | 500 | Users to simulate |
| `SIM_DAYS` | 45 | Simulation duration (days) |
| `SEQUENCE_LEN` | 10 | Sessions per LSTM sequence |
| `LSTM_HIDDEN` | 128 | LSTM hidden size |
| `LSTM_LAYERS` | 2 | LSTM stacked layers |
| `NUM_EPOCHS` | 60 | Max training epochs |
| `SHAP_EXPLAIN_SAMPLES` | 500 | Rows used for SHAP computation |
| `CHURN_HIGH_RISK` | 0.65 | Threshold for high churn alert |
| `QOE_GOOD_THRESHOLD` | 3.5 | QoE score = "good" |

---

## Data Schema

Each session record contains **37 features** across 5 groups:

### Network QoS
`latency` · `jitter` · `packet_loss` · `throughput` · `retransmission_rate` · `rsrp` · `rsrq` · `sinr` · `congestion_level`

### Application QoE
`video_startup_delay` · `buffering_ratio` · `rebuffer_count` · `bitrate` · `page_load_time` · `ttfb`

### User Behaviour
`session_duration` · `session_frequency` · `time_between_sessions` · `retries_count` · `abandonment_flag` · `usage_trend`

### Context
`device_type` · `network_type` · `region_id` · `time_of_day` · `plan_type`

### Labels
`qoe_score` · `qoe_class` · `churn_label` · `churn_probability`

---

## Models

### QoE LSTM
- **Input:** sequences of 10 consecutive sessions
- **Architecture:** 2-layer LSTM → Multi-head attention → Dual head (regression + 3-class)
- **Output:** QoE score [1–5] + QoE class (good/medium/poor)
- **Loss:** 0.6 × MSE (score) + 0.4 × CrossEntropy (class)

### Churn LSTM
- **Input:** sequences of 10 sessions
- **Architecture:** 2-layer **bidirectional** LSTM → attention → binary head
- **Output:** churn probability [0–1]
- **Loss:** Binary cross-entropy with class-imbalance weighting

### XGBoost (Tabular Baseline)
- Full engineered feature set (no sequencing)
- F1-optimal threshold calibration for churn
- Provides fast, explainable baseline alongside LSTM

---

## Explainable AI

SHAP (`shap.TreeExplainer`) is used for XGBoost models:

**Global explanations** — Which features matter most across all users?  
**Local explanations** — For each user, what drove *their* prediction?  
**Churn drivers** — Which features are responsible for elevated churn risk?  
**Root cause ranking** — Ranked by combined QoE + churn impact score

---

## Dashboard Sections

| Section | Key Visualisations |
|---|---|
| Executive Overview | KPI cards, QoE trend ± IQR, churn timeline, profile breakdown |
| Network Health | Region × day heatmap, peak hour analysis, congestion flow, network type comparison |
| User Behavior | Session decay, usage trend cohorts, plan type analysis, abandonment rate |
| QoE & Churn Predictions | Risk segmentation donut, probability distributions, per-user timeline |
| XAI Insights | SHAP bar charts (global), per-user contribution waterfall, decision summary |
| Root Cause Analysis | Day-level anomaly detection, correlation ranking, impact table |
| Proactive Alerts | Forecast chart, at-risk user table, ranked intervention recommendations |

---

## Tech Stack

| Layer | Library |
|---|---|
| Deep learning | PyTorch 2.x (LSTM + MultiheadAttention) |
| Gradient boosting | XGBoost 2.x |
| Explainability | SHAP (TreeExplainer) |
| Feature engineering | Pandas, NumPy, scikit-learn |
| Dashboard | Streamlit 1.32+ |
| Charts | Plotly 5.x |
| Data persistence | Parquet (pyarrow), Joblib |
| LLM data generation | Ollama (local — llama3, mistral) |

---

## Troubleshooting

**`FileNotFoundError: No dataset found`**  
→ Run `python scripts/generate_data.py` first.

**`SHAP values not found`**  
→ Run `python scripts/train_models.py` — SHAP is computed automatically after training.

**Ollama not available**  
→ The system automatically falls back to the mathematical synthetic generator. No action needed.

**CUDA out of memory**  
→ Reduce `BATCH_SIZE` in `config.py` (try 32 or 16).

**Dashboard loads but shows `No data matches filters`**  
→ Reset the sidebar filters to "All" / full day range.

---

## License

MIT — free for commercial and research use.
