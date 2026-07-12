"""
Mathematically-grounded synthetic data generator.

Design principles
─────────────────
• Temporal consistency via AR(1) processes — values evolve smoothly over time.
• Realistic feature correlations: packet_loss → buffering, latency → startup_delay, etc.
• Five distinct user profiles drive different degradation trajectories.
• QoE score and churn probability are derived from physics, not random draws.
"""

from __future__ import annotations

import uuid
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    NUM_USERS, SIM_DAYS, MIN_SESSIONS_PER_DAY, MAX_SESSIONS_PER_DAY,
    RANDOM_SEED, USER_PROFILE_WEIGHTS, QOE_GOOD_THRESHOLD,
    QOE_MEDIUM_THRESHOLD, CHURN_HIGH_RISK, CHURN_MEDIUM_RISK,
)
from src.data_generation.schema import (
    CONGESTION_LEVELS, USAGE_TRENDS, DEVICE_TYPES, NETWORK_TYPES,
    TIMES_OF_DAY, PLAN_TYPES, QOE_CLASSES,
)

warnings.filterwarnings("ignore")
rng = np.random.default_rng(RANDOM_SEED)


# ── Profile baseline configs ──────────────────────────────────────────────────
PROFILE_CONFIGS: Dict[str, dict] = {
    "normal": {
        "latency_base": 45,   "latency_noise": 12,
        "packet_loss_base": 0.5, "throughput_base": 80,
        "qoe_base": 4.0,      "churn_base": 0.08,
        "degrade_rate": 0.0,  "dropout_prob": 0.02,
        "plan_premium_prob": 0.35,
    },
    "gradual_degrade": {
        "latency_base": 60,   "latency_noise": 20,
        "packet_loss_base": 1.5, "throughput_base": 50,
        "qoe_base": 3.8,      "churn_base": 0.15,
        "degrade_rate": 0.015,"dropout_prob": 0.05,
        "plan_premium_prob": 0.20,
    },
    "sudden_failure": {
        "latency_base": 50,   "latency_noise": 80,
        "packet_loss_base": 1.0, "throughput_base": 70,
        "qoe_base": 3.5,      "churn_base": 0.25,
        "degrade_rate": 0.0,  "dropout_prob": 0.08,
        "plan_premium_prob": 0.30,
    },
    "silent_churn": {
        "latency_base": 90,   "latency_noise": 25,
        "packet_loss_base": 3.0, "throughput_base": 30,
        "qoe_base": 2.8,      "churn_base": 0.55,
        "degrade_rate": 0.02, "dropout_prob": 0.20,
        "plan_premium_prob": 0.10,
    },
    "premium": {
        "latency_base": 20,   "latency_noise": 5,
        "packet_loss_base": 0.1, "throughput_base": 200,
        "qoe_base": 4.7,      "churn_base": 0.03,
        "degrade_rate": 0.0,  "dropout_prob": 0.005,
        "plan_premium_prob": 0.90,
    },
}


class SyntheticGenerator:
    """Generates a complete, temporally-consistent QoE dataset."""

    def __init__(
        self,
        num_users: int = NUM_USERS,
        sim_days: int = SIM_DAYS,
        seed: int = RANDOM_SEED,
    ):
        self.num_users = num_users
        self.sim_days  = sim_days
        self.rng       = np.random.default_rng(seed)
        self.start_date = datetime(2024, 1, 1)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, verbose: bool = True) -> pd.DataFrame:
        """Return a DataFrame with all users and sessions."""
        profiles = self._assign_profiles()
        records: List[dict] = []

        iter_users = tqdm(range(self.num_users), desc="Generating users") if verbose else range(self.num_users)
        for uid in iter_users:
            user_records = self._simulate_user(uid, profiles[uid])
            records.extend(user_records)

        df = pd.DataFrame(records)
        df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
        return df

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _assign_profiles(self) -> List[str]:
        profiles = list(USER_PROFILE_WEIGHTS.keys())
        weights  = list(USER_PROFILE_WEIGHTS.values())
        return self.rng.choice(profiles, size=self.num_users, p=weights).tolist()

    def _simulate_user(self, uid: int, profile: str) -> List[dict]:
        cfg      = PROFILE_CONFIGS[profile]
        user_id  = f"U{uid:05d}"
        region   = int(self.rng.integers(1, 21))
        device   = self.rng.choice(DEVICE_TYPES, p=[0.55, 0.30, 0.15])
        net_type = self.rng.choice(NETWORK_TYPES, p=[0.40, 0.30, 0.30])
        plan     = "premium" if self.rng.random() < cfg["plan_premium_prob"] else "basic"

        # Persistent AR(1) state for temporal consistency
        latency_state    = float(cfg["latency_base"])
        pkt_loss_state   = float(cfg["packet_loss_base"])
        throughput_state = float(cfg["throughput_base"])

        # Failure windows for sudden_failure profile
        failure_days: List[Tuple[int, int]] = []
        if profile == "sudden_failure" and self.sim_days > 12:
            n_failures = int(self.rng.integers(1, 4))
            for _ in range(n_failures):
                start = int(self.rng.integers(5, self.sim_days - 5))
                duration = int(self.rng.integers(1, 4))
                failure_days.append((start, start + duration))

        # Silent churn: usage drops linearly after churn_start_day
        sc_lo = max(1, int(self.sim_days * 0.4))
        sc_hi = max(sc_lo + 1, int(self.sim_days * 0.7))
        churn_start_day = (int(self.rng.integers(sc_lo, sc_hi))
                           if profile == "silent_churn" else self.sim_days + 1)

        records: List[dict] = []
        prev_session_time: datetime | None = None
        daily_session_counts: List[int] = []

        for day in range(self.sim_days):
            # Skip day if user dropped out
            dropout_p = cfg["dropout_prob"]
            if profile == "silent_churn" and day >= churn_start_day:
                dropout_p = min(0.70, dropout_p + 0.04 * (day - churn_start_day))
            if self.rng.random() < dropout_p and day > 2:
                daily_session_counts.append(0)
                continue

            # Session count with usage-decay for silent_churn
            max_s = MAX_SESSIONS_PER_DAY
            if profile == "silent_churn" and day >= churn_start_day:
                decay = 1.0 - 0.05 * (day - churn_start_day)
                max_s = max(1, int(max_s * decay))

            n_sessions = int(self.rng.integers(MIN_SESSIONS_PER_DAY, max_s + 1))
            daily_session_counts.append(n_sessions)

            # Network state evolution (AR process + degradation drift)
            degrade_factor = 1.0 + cfg["degrade_rate"] * day
            in_failure = any(s <= day < e for s, e in failure_days)

            if in_failure:
                latency_state    = self._ar_step(latency_state,    cfg["latency_base"] * 4, cfg["latency_noise"] * 3, 0.5)
                pkt_loss_state   = self._ar_step(pkt_loss_state,   12.0,  3.0, 0.5)
                throughput_state = self._ar_step(throughput_state, cfg["throughput_base"] * 0.1, 5.0, 0.5)
            else:
                latency_state    = self._ar_step(latency_state,    cfg["latency_base"] * degrade_factor, cfg["latency_noise"], 0.85)
                pkt_loss_state   = self._ar_step(pkt_loss_state,   cfg["packet_loss_base"] * degrade_factor, 0.5, 0.85)
                throughput_state = self._ar_step(throughput_state, cfg["throughput_base"] / degrade_factor, 10.0, 0.85)

            latency_state    = np.clip(latency_state,    5,   350)
            pkt_loss_state   = np.clip(pkt_loss_state,   0,   15)
            throughput_state = np.clip(throughput_state, 0.5, 250)

            for s in range(n_sessions):
                session_id  = str(uuid.uuid4())[:8]
                hour        = int(self._sample_hour())
                ts          = self.start_date + timedelta(days=day, hours=hour, minutes=int(self.rng.integers(0, 60)))

                session_freq     = float(n_sessions)
                time_between     = float((ts - prev_session_time).total_seconds() / 60) if prev_session_time else float(self.rng.integers(60, 1440))

                row = self._build_session(
                    user_id, session_id, ts, day, profile,
                    latency_state, pkt_loss_state, throughput_state,
                    session_freq, time_between, in_failure, degrade_factor,
                    device, net_type, region, plan,
                    day, churn_start_day, daily_session_counts,
                )
                records.append(row)
                prev_session_time = ts

        return records

    def _build_session(
        self, user_id, session_id, ts, day, profile,
        latency, pkt_loss, throughput,
        session_freq, time_between, in_failure, degrade_factor,
        device, net_type, region, plan,
        current_day, churn_start_day, daily_counts,
    ) -> dict:

        cfg = PROFILE_CONFIGS[profile]

        # ── Network QoS features ─────────────────────────────────────────
        jitter              = np.clip(latency * rng.uniform(0.1, 0.4) + rng.normal(0, 5), 1, 80)
        retrans_rate        = np.clip(pkt_loss * 0.05 + rng.uniform(0, 0.02), 0, 0.20)
        rsrp                = float(np.clip(-85 - pkt_loss * 2 + rng.normal(0, 5), -140, -44))
        rsrq                = float(np.clip(-9 - pkt_loss * 0.5 + rng.normal(0, 2), -20, -3))
        sinr                = float(np.clip(20 - pkt_loss * 1.5 + rng.normal(0, 3), -10, 40))

        if pkt_loss > 5 or latency > 150:
            congestion = "high"
        elif pkt_loss > 2 or latency > 80:
            congestion = "medium"
        else:
            congestion = "low"

        # ── App QoE features (correlated with network state) ──────────────
        startup_delay   = np.clip(0.5 + latency * 0.02 + pkt_loss * 0.3 + rng.normal(0, 0.5), 0.1, 12)
        buffering_ratio = np.clip(pkt_loss * 0.02 + rng.uniform(0, 0.05), 0, 0.40)
        rebuffer_count  = int(np.clip(int(buffering_ratio * 40 + rng.poisson(1)), 0, 20))
        bitrate         = np.clip(throughput * 0.3 - pkt_loss * 0.5 + rng.normal(0, 2), 0.3, 50)
        page_load       = np.clip(0.3 + latency * 0.03 + rng.normal(0, 0.5), 0.2, 15)
        ttfb            = np.clip(latency * 0.005 + rng.uniform(0.05, 0.5), 0.05, 3.0)

        # ── User behaviour features ───────────────────────────────────────
        sess_duration = float(np.clip(rng.normal(45, 20) * (1 - buffering_ratio * 2), 1, 180))
        retries       = int(np.clip(int(rng.poisson(pkt_loss * 0.5)), 0, 10))
        abandon_flag  = int(buffering_ratio > 0.20 or startup_delay > 8 or rng.random() < 0.05)

        # Usage trend based on session history
        if len(daily_counts) < 3:
            usage_trend = "stable"
        else:
            recent  = np.mean(daily_counts[-3:])
            earlier = np.mean(daily_counts[:-3]) if len(daily_counts) > 3 else recent
            if recent < earlier * 0.7:
                usage_trend = "decreasing"
            elif recent > earlier * 1.2:
                usage_trend = "increasing"
            else:
                usage_trend = "stable"

        # ── Context ───────────────────────────────────────────────────────
        hour_val  = ts.hour
        if 6 <= hour_val < 12:
            tod = "morning"
        elif 12 <= hour_val < 17:
            tod = "afternoon"
        elif 17 <= hour_val < 22:
            tod = "evening"
        else:
            tod = "night"

        # ── QoE score (physics-based formula) ────────────────────────────
        qoe = self._compute_qoe(latency, pkt_loss, throughput, buffering_ratio, startup_delay, plan)

        # ── Churn probability ─────────────────────────────────────────────
        churn_prob = self._compute_churn(
            qoe, profile, current_day, churn_start_day,
            usage_trend, abandon_flag, cfg["churn_base"]
        )
        churn_label = int(churn_prob > 0.5 and current_day > self.sim_days * 0.6)

        # QoE class
        if qoe >= QOE_GOOD_THRESHOLD:
            qoe_class = "good"
        elif qoe >= QOE_MEDIUM_THRESHOLD:
            qoe_class = "medium"
        else:
            qoe_class = "poor"

        return {
            "user_id": user_id, "session_id": session_id,
            "timestamp": ts.isoformat(), "day": day, "user_profile": profile,
            "latency": round(latency, 2), "jitter": round(jitter, 2),
            "packet_loss": round(pkt_loss, 3), "throughput": round(throughput, 2),
            "retransmission_rate": round(retrans_rate, 4),
            "rsrp": round(rsrp, 1), "rsrq": round(rsrq, 1), "sinr": round(sinr, 1),
            "congestion_level": congestion,
            "video_startup_delay": round(startup_delay, 3),
            "buffering_ratio": round(buffering_ratio, 4),
            "rebuffer_count": rebuffer_count, "bitrate": round(bitrate, 2),
            "page_load_time": round(page_load, 3), "ttfb": round(ttfb, 4),
            "session_duration": round(sess_duration, 1),
            "session_frequency": session_freq,
            "time_between_sessions": round(time_between, 1),
            "retries_count": retries, "abandonment_flag": abandon_flag,
            "usage_trend": usage_trend,
            "device_type": device, "network_type": net_type,
            "region_id": region, "time_of_day": tod, "plan_type": plan,
            "qoe_score": round(qoe, 3), "qoe_class": qoe_class,
            "churn_label": churn_label, "churn_probability": round(churn_prob, 4),
        }

    # ── Physics-based scoring ─────────────────────────────────────────────────

    def _compute_qoe(
        self, latency: float, pkt_loss: float, throughput: float,
        buffering: float, startup: float, plan: str,
    ) -> float:
        """
        ITU-T G.1010 inspired E-model approximation.
        Returns score in [1, 5].
        """
        # Latency penalty (logarithmic)
        lat_factor    = np.clip(1.0 - np.log1p(latency / 50) * 0.25, 0, 1)
        # Packet loss penalty
        pkt_factor    = np.clip(1.0 - pkt_loss * 0.12, 0, 1)
        # Throughput satisfaction
        tput_factor   = np.clip(np.log1p(throughput / 20) / np.log1p(10), 0, 1)
        # Buffering penalty
        buf_factor    = np.clip(1.0 - buffering * 3.5, 0, 1)
        # Startup penalty
        start_factor  = np.clip(1.0 - startup * 0.08, 0, 1)

        # Premium plan gets a slight boost (SLA)
        plan_boost    = 0.1 if plan == "premium" else 0.0

        raw = (0.25 * lat_factor + 0.20 * pkt_factor + 0.20 * tput_factor
               + 0.25 * buf_factor + 0.10 * start_factor) + plan_boost
        return float(np.clip(raw * 4.0 + 1.0, 1.0, 5.0))

    def _compute_churn(
        self, qoe: float, profile: str, day: int, churn_start: int,
        usage_trend: str, abandon: int, base_prob: float,
    ) -> float:
        """
        Logistic-function churn model driven by QoE and behavioural signals.
        """
        # QoE contribution (lower QoE → higher churn risk)
        qoe_signal = max(0, (3.0 - qoe) / 3.0) * 0.40

        # Behavioural signals
        trend_signal   = {"decreasing": 0.20, "stable": 0.05, "increasing": -0.05}[usage_trend]
        abandon_signal = abandon * 0.10

        # Silent churn profile: probability ramps up after churn_start
        temporal_signal = 0.0
        if profile == "silent_churn" and day >= churn_start:
            temporal_signal = min(0.30, 0.015 * (day - churn_start))
        elif profile == "gradual_degrade":
            temporal_signal = min(0.15, 0.004 * day)

        raw = base_prob + qoe_signal + trend_signal + abandon_signal + temporal_signal
        return float(np.clip(raw + self.rng.normal(0, 0.03), 0.0, 1.0))

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _ar_step(current: float, target: float, noise_std: float, ar_coef: float) -> float:
        """AR(1) mean-reversion step."""
        return ar_coef * current + (1 - ar_coef) * target + float(rng.normal(0, noise_std))

    def _sample_hour(self) -> int:
        """Sample hour with realistic peak distribution."""
        weights = np.array([
            0.3, 0.2, 0.1, 0.1, 0.1, 0.2,  # 0-5
            0.5, 1.0, 1.5, 1.2, 1.0, 1.0,  # 6-11
            1.2, 1.0, 0.9, 1.0, 1.5, 2.0,  # 12-17
            2.5, 2.5, 2.0, 1.5, 1.0, 0.5,  # 18-23
        ])
        weights /= weights.sum()
        return int(self.rng.choice(np.arange(24), p=weights))


def generate_and_save(
    out_dir: str | None = None,
    num_users: int = NUM_USERS,
    sim_days: int = SIM_DAYS,
    verbose: bool = True,
) -> pd.DataFrame:
    """Entry point: generate dataset and persist to parquet + csv."""
    from pathlib import Path
    from config import GENERATED_DIR, SAMPLE_DIR

    gen = SyntheticGenerator(num_users=num_users, sim_days=sim_days)
    df  = gen.generate(verbose=verbose)

    save_dir = Path(out_dir) if out_dir else GENERATED_DIR
    save_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = save_dir / "qoe_dataset.parquet"
    csv_path     = save_dir / "qoe_dataset.csv"
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)

    # Also save a small sample (100 users) for fast testing
    sample_users = df["user_id"].unique()[:100]
    sample_df    = df[df["user_id"].isin(sample_users)]
    sample_df.to_parquet(SAMPLE_DIR / "sample_dataset.parquet", index=False)
    sample_df.to_csv(SAMPLE_DIR / "sample_dataset.csv", index=False)

    if verbose:
        print(f"\n✓ Dataset saved → {parquet_path}")
        print(f"  Rows: {len(df):,}  |  Users: {df['user_id'].nunique():,}")
        print(f"  Churn rate: {df['churn_label'].mean():.1%}")
        print(f"  Avg QoE:    {df['qoe_score'].mean():.2f}")

    return df
