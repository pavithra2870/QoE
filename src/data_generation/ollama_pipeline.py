"""
Ollama multi-model prompting pipeline.

Architecture
────────────
Model 1 (network)  → raw QoS + app metrics for a session batch
Model 2 (behavior) → user behaviour patterns and temporal trends
Model 3 (labels)   → QoE scores and churn labels with logical reasoning

Each model returns structured JSON that is validated and merged.
Falls back to the synthetic generator if Ollama is unavailable.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from config import (
    OLLAMA_BASE_URL, OLLAMA_TIMEOUT, OLLAMA_MODELS, OLLAMA_BATCH_SIZE,
    NUM_USERS, SIM_DAYS,
)
from src.data_generation.synthetic_generator import SyntheticGenerator

logger = logging.getLogger(__name__)

# ── Prompt templates ──────────────────────────────────────────────────────────

NETWORK_PROMPT = """\
You are a telecom network simulation engine. Generate EXACTLY {n} JSON records for network sessions.

User profile: {profile}
Day in simulation: {day} of {total_days}
Network type: {network_type}
Region: {region_id}

Each record must follow this exact schema:
{{
  "latency": <float, ms, 5-350>,
  "jitter": <float, ms, 1-80>,
  "packet_loss": <float, %, 0-15>,
  "throughput": <float, Mbps, 0.5-250>,
  "retransmission_rate": <float, 0-0.2>,
  "rsrp": <float, dBm, -140 to -44>,
  "rsrq": <float, dB, -20 to -3>,
  "sinr": <float, dB, -10 to 40>,
  "congestion_level": <"low"|"medium"|"high">,
  "video_startup_delay": <float, s, 0.1-12>,
  "buffering_ratio": <float, 0-0.4>,
  "rebuffer_count": <int, 0-20>,
  "bitrate": <float, Mbps, 0.3-50>,
  "page_load_time": <float, s, 0.2-15>,
  "ttfb": <float, s, 0.05-3>
}}

Rules:
- Profile "{profile}" means: {profile_desc}
- packet_loss and buffering_ratio must be positively correlated
- latency > 150ms implies congestion_level = "high"
- Higher packet_loss → lower bitrate and higher rebuffer_count
- Return ONLY a JSON array of {n} objects, no extra text.
"""

BEHAVIOR_PROMPT = """\
You are a user behaviour analyst for a telecom company. Generate EXACTLY {n} JSON records.

User profile: {profile}
Day: {day} of {total_days}
Device: {device_type}
Plan: {plan_type}
QoE context: average QoE so far is {avg_qoe:.1f}/5.0

Each record schema:
{{
  "session_duration": <float, minutes, 1-180>,
  "session_frequency": <float, sessions per day, 1-8>,
  "time_between_sessions": <float, minutes, 10-1440>,
  "retries_count": <int, 0-10>,
  "abandonment_flag": <0 or 1>,
  "usage_trend": <"increasing"|"stable"|"decreasing">
}}

Rules:
- Profile "{profile}" context: {profile_desc}
- If QoE < 2.5 → abandonment_flag likely 1, session_duration shorter
- Silent churn users: usage_trend = "decreasing", session_frequency drops each day
- Normal users: usage_trend mostly "stable"
- Return ONLY a JSON array of {n} objects, no extra text.
"""

LABELS_PROMPT = """\
You are a QoE scoring expert. Given network and behavior data, assign QoE and churn labels.
Generate EXACTLY {n} JSON label records.

Context summary per session:
{context_summary}

Each record schema:
{{
  "qoe_score": <float, 1.0-5.0, one decimal>,
  "qoe_class": <"good"|"medium"|"poor">,
  "churn_probability": <float, 0.0-1.0>,
  "churn_label": <0 or 1>
}}

Rules:
- qoe_score >= 3.5 → qoe_class = "good"
- qoe_score 2.5-3.4 → qoe_class = "medium"
- qoe_score < 2.5 → qoe_class = "poor"
- churn_label = 1 only if churn_probability > 0.5 AND this is past day {churn_threshold}
- High packet_loss, high buffering → low qoe_score → high churn_probability
- Return ONLY a JSON array of {n} objects, no extra text.
"""

PROFILE_DESCRIPTIONS = {
    "normal":          "Stable usage, good network conditions, satisfied user",
    "gradual_degrade": "Slowly deteriorating network conditions, user becoming frustrated",
    "sudden_failure":  "Occasional sudden network outages, then recovery",
    "silent_churn":    "Quietly reducing usage due to poor experience, likely to churn",
    "premium":         "High-quality connection, premium SLA, very satisfied user",
}


class OllamaPipeline:
    """
    Multi-model Ollama pipeline for realistic synthetic data generation.
    Automatically falls back to the mathematical generator if Ollama is down.
    """

    def __init__(self, base_url: str = OLLAMA_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._available_models: Optional[List[str]] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Check if Ollama is reachable."""
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def available_models(self) -> List[str]:
        if self._available_models is None:
            try:
                r = requests.get(f"{self.base_url}/api/tags", timeout=5)
                data = r.json()
                self._available_models = [m["name"].split(":")[0] for m in data.get("models", [])]
            except Exception:
                self._available_models = []
        return self._available_models

    def generate(
        self,
        num_users: int = NUM_USERS,
        sim_days: int = SIM_DAYS,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Attempt Ollama-enhanced generation.
        Falls back to pure synthetic if Ollama is unavailable.
        """
        if not self.is_available():
            if verbose:
                print("⚠  Ollama not available — using mathematical synthetic generator.")
            return self._fallback(num_users, sim_days, verbose)

        avail = self.available_models()
        if verbose:
            print(f"✓ Ollama online. Available models: {avail}")

        # Remap configured models to whatever is available
        model_map = self._resolve_models(avail)
        if not model_map:
            if verbose:
                print("⚠  No usable models found — falling back.")
            return self._fallback(num_users, sim_days, verbose)

        if verbose:
            print(f"  Using model map: {model_map}")

        return self._generate_with_ollama(model_map, num_users, sim_days, verbose)

    # ── Core pipeline ─────────────────────────────────────────────────────────

    def _generate_with_ollama(
        self, model_map: Dict[str, str],
        num_users: int, sim_days: int, verbose: bool,
    ) -> pd.DataFrame:
        from src.data_generation.synthetic_generator import (
            SyntheticGenerator, PROFILE_CONFIGS,
        )
        import uuid
        from datetime import datetime, timedelta
        from config import USER_PROFILE_WEIGHTS, RANDOM_SEED

        rng = np.random.default_rng(RANDOM_SEED)
        gen = SyntheticGenerator(num_users=num_users, sim_days=sim_days)
        profiles = gen._assign_profiles()

        all_records: List[dict] = []
        start_date = datetime(2024, 1, 1)

        network_model  = model_map.get("network",  model_map.get("default"))
        behavior_model = model_map.get("behavior", model_map.get("default"))
        labels_model   = model_map.get("labels",   model_map.get("default"))

        for uid in range(num_users):
            profile  = profiles[uid]
            cfg      = PROFILE_CONFIGS[profile]
            user_id  = f"U{uid:05d}"
            region   = int(rng.integers(1, 21))
            device   = rng.choice(["mobile", "desktop", "tablet"], p=[0.55, 0.30, 0.15])
            net_type = rng.choice(["4G", "5G", "WiFi"], p=[0.40, 0.30, 0.30])
            plan     = "premium" if rng.random() < cfg["plan_premium_prob"] else "basic"

            day_records: List[dict] = []
            running_qoe = cfg["qoe_base"]

            for day in range(sim_days):
                n = int(rng.integers(1, MAX_SESSIONS_PER_DAY := 8))
                batch_size = min(n, OLLAMA_BATCH_SIZE)

                # Step 1: Network metrics via Model 1
                net_records = self._call_model(
                    network_model,
                    NETWORK_PROMPT.format(
                        n=batch_size, profile=profile, day=day,
                        total_days=sim_days, network_type=net_type, region_id=region,
                        profile_desc=PROFILE_DESCRIPTIONS[profile],
                    ),
                    expected_keys=["latency", "packet_loss", "throughput"],
                    n=batch_size,
                )

                # Step 2: Behaviour via Model 2
                beh_records = self._call_model(
                    behavior_model,
                    BEHAVIOR_PROMPT.format(
                        n=batch_size, profile=profile, day=day,
                        total_days=sim_days, device_type=device, plan_type=plan,
                        avg_qoe=running_qoe,
                        profile_desc=PROFILE_DESCRIPTIONS[profile],
                    ),
                    expected_keys=["session_duration", "abandonment_flag"],
                    n=batch_size,
                )

                # Step 3: Labels via Model 3
                ctx_summary = "\n".join(
                    f"Session {i+1}: latency={net_records[i].get('latency', 50):.0f}ms, "
                    f"packet_loss={net_records[i].get('packet_loss', 1):.1f}%, "
                    f"buffering={net_records[i].get('buffering_ratio', 0.05):.2f}"
                    for i in range(batch_size)
                )
                label_records = self._call_model(
                    labels_model,
                    LABELS_PROMPT.format(
                        n=batch_size, context_summary=ctx_summary,
                        churn_threshold=int(sim_days * 0.6),
                    ),
                    expected_keys=["qoe_score", "churn_probability"],
                    n=batch_size,
                )

                # Merge the three outputs
                for i in range(batch_size):
                    net = net_records[i]
                    beh = beh_records[i]
                    lab = label_records[i]

                    hour = int(gen._sample_hour())
                    ts   = start_date + timedelta(days=day, hours=hour,
                                                   minutes=int(rng.integers(0, 60)))

                    qoe_s = float(np.clip(lab.get("qoe_score", running_qoe), 1, 5))
                    running_qoe = 0.9 * running_qoe + 0.1 * qoe_s  # EMA

                    if qoe_s >= 3.5:
                        qoe_class = "good"
                    elif qoe_s >= 2.5:
                        qoe_class = "medium"
                    else:
                        qoe_class = "poor"

                    record = {
                        "user_id": user_id, "session_id": str(uuid.uuid4())[:8],
                        "timestamp": ts.isoformat(), "day": day, "user_profile": profile,
                        **{k: net.get(k, 0) for k in [
                            "latency", "jitter", "packet_loss", "throughput",
                            "retransmission_rate", "rsrp", "rsrq", "sinr", "congestion_level",
                            "video_startup_delay", "buffering_ratio", "rebuffer_count",
                            "bitrate", "page_load_time", "ttfb",
                        ]},
                        **{k: beh.get(k, 0) for k in [
                            "session_duration", "session_frequency", "time_between_sessions",
                            "retries_count", "abandonment_flag", "usage_trend",
                        ]},
                        "device_type": device, "network_type": net_type,
                        "region_id": region,
                        "time_of_day": self._hour_to_tod(hour),
                        "plan_type": plan,
                        "qoe_score": round(qoe_s, 3),
                        "qoe_class": qoe_class,
                        "churn_probability": round(float(np.clip(lab.get("churn_probability", 0.1), 0, 1)), 4),
                        "churn_label": int(lab.get("churn_label", 0)),
                    }
                    day_records.append(record)

            all_records.extend(day_records)
            if verbose and uid % 50 == 0:
                print(f"  User {uid+1}/{num_users} processed via Ollama")

        return pd.DataFrame(all_records)

    # ── Ollama HTTP helper ────────────────────────────────────────────────────

    def _call_model(
        self,
        model: str,
        prompt: str,
        expected_keys: List[str],
        n: int,
        retries: int = 2,
    ) -> List[dict]:
        """Call Ollama generate endpoint with JSON parsing and validation."""
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.4, "num_predict": 2048},
        }
        for attempt in range(retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                    timeout=OLLAMA_TIMEOUT,
                )
                resp.raise_for_status()
                raw = resp.json().get("response", "[]")
                records = self._parse_json_array(raw, n)
                if records and all(k in records[0] for k in expected_keys):
                    return records
            except Exception as e:
                logger.warning(f"Ollama attempt {attempt+1} failed: {e}")
                time.sleep(1)

        # Return empty dicts so the pipeline can fill defaults
        return [{} for _ in range(n)]

    def _parse_json_array(self, text: str, n: int) -> List[dict]:
        """Extract a JSON array from free-form LLM output."""
        text = text.strip()
        # Find the first [ and last ]
        start = text.find("[")
        end   = text.rfind("]") + 1
        if start >= 0 and end > start:
            try:
                arr = json.loads(text[start:end])
                if isinstance(arr, list):
                    return arr[:n]
            except json.JSONDecodeError:
                pass
        return []

    def _resolve_models(self, available: List[str]) -> Dict[str, str]:
        """Map configured model names to available ones (fuzzy match)."""
        result: Dict[str, str] = {}
        for role, preferred in OLLAMA_MODELS.items():
            if preferred in available:
                result[role] = preferred
            elif available:
                result[role] = available[0]  # use first available
        if not result and available:
            result["default"] = available[0]
        return result

    @staticmethod
    def _hour_to_tod(hour: int) -> str:
        if 6 <= hour < 12:   return "morning"
        elif 12 <= hour < 17: return "afternoon"
        elif 17 <= hour < 22: return "evening"
        else:                  return "night"

    @staticmethod
    def _fallback(num_users: int, sim_days: int, verbose: bool) -> pd.DataFrame:
        from src.data_generation.synthetic_generator import SyntheticGenerator
        gen = SyntheticGenerator(num_users=num_users, sim_days=sim_days)
        return gen.generate(verbose=verbose)
