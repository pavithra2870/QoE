"""
SHAP-based Explainable AI module.

Provides:
  - Global feature importance (TreeExplainer for XGBoost)
  - Local per-user explanations
  - Root cause analysis (top contributing features)
  - Churn driver attribution
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from config import (
    MODELS_DIR, SHAP_BACKGROUND_SAMPLES, SHAP_EXPLAIN_SAMPLES, RANDOM_SEED,
)

logger = logging.getLogger(__name__)


class QoEExplainer:
    """
    SHAP explainer for the QoE XGBoost model.
    Uses TreeExplainer (exact, fast for tree ensembles).
    """

    def __init__(self, model, feature_names: List[str]):
        self.model         = model
        self.feature_names = feature_names
        self.explainer: Optional[shap.TreeExplainer] = None
        self.shap_values:  Optional[np.ndarray]      = None
        self.X_background: Optional[np.ndarray]      = None

    def fit(self, X_background: np.ndarray) -> "QoEExplainer":
        """Build explainer from background samples (SHAP baseline)."""
        n = min(SHAP_BACKGROUND_SAMPLES, len(X_background))
        idx = np.random.default_rng(RANDOM_SEED).choice(len(X_background), n, replace=False)
        self.X_background = X_background[idx]
        booster = self.model.model.get_booster()
        # Fix malformed base_score if present
        try:
            base_score = booster.attributes().get('base_score')
            if base_score and isinstance(base_score, str):
                import ast
                parsed = ast.literal_eval(base_score)
                booster.set_attr(base_score=str(float(parsed[0]) if isinstance(parsed, list) else float(parsed)))
        except Exception:
            pass
        self.explainer = shap.TreeExplainer(booster, data=self.X_background)
        return self

    def explain_global(self, X: np.ndarray) -> pd.DataFrame:
        """
        Compute SHAP values for a sample and return mean |SHAP| per feature.
        """
        if self.explainer is None:
            raise RuntimeError("Call .fit() first.")
        n = min(SHAP_EXPLAIN_SAMPLES, len(X))
        idx = np.random.default_rng(RANDOM_SEED).choice(len(X), n, replace=False)
        X_sample = X[idx]
        sv = self.explainer.shap_values(X_sample)
        self.shap_values = sv
        importance = np.abs(sv).mean(axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "mean_shap": importance})
              .sort_values("mean_shap", ascending=False)
              .reset_index(drop=True)
        )

    def explain_instance(self, x: np.ndarray) -> pd.DataFrame:
        """SHAP values for a single instance (row vector)."""
        if self.explainer is None:
            raise RuntimeError("Call .fit() first.")
        if x.ndim == 1:
            x = x.reshape(1, -1)
        sv = self.explainer.shap_values(x)[0]
        df = pd.DataFrame({
            "feature":    self.feature_names,
            "shap_value": sv,
            "abs_shap":   np.abs(sv),
        }).sort_values("abs_shap", ascending=False)
        df["direction"] = df["shap_value"].apply(lambda v: "↑ increases score" if v > 0 else "↓ decreases score")
        return df.reset_index(drop=True)

    def top_degradation_drivers(self, X: np.ndarray, top_k: int = 10) -> pd.DataFrame:
        """
        For predictions below QoE threshold, identify top features
        driving the degradation (negative SHAP contributors).
        """
        if self.explainer is None:
            raise RuntimeError("Call .fit() first.")
        sv = self.explainer.shap_values(X)
        neg_shap = np.where(sv < 0, sv, 0)  # only negative contributions
        mean_neg = neg_shap.mean(axis=0)
        df = pd.DataFrame({
            "feature":        self.feature_names,
            "avg_negative_shap": mean_neg,
        }).sort_values("avg_negative_shap").head(top_k)
        df["impact_pct"] = (df["avg_negative_shap"].abs() /
                            df["avg_negative_shap"].abs().sum() * 100).round(1)
        return df.reset_index(drop=True)


class ChurnExplainer:
    """
    SHAP explainer for the Churn XGBoost model.
    Focuses on features driving high churn probability.
    """

    def __init__(self, model, feature_names: List[str]):
        self.model         = model
        self.feature_names = feature_names
        self.explainer: Optional[shap.TreeExplainer] = None
        self.shap_values:  Optional[np.ndarray]      = None

    def fit(self, X_background: np.ndarray) -> "ChurnExplainer":
        n = min(SHAP_BACKGROUND_SAMPLES, len(X_background))
        idx = np.random.default_rng(RANDOM_SEED).choice(len(X_background), n, replace=False)
        booster = self.model.model.get_booster()
        # Fix malformed base_score if present
        try:
            base_score = booster.attributes().get('base_score')
            if base_score and isinstance(base_score, str):
                import ast
                parsed = ast.literal_eval(base_score)
                booster.set_attr(base_score=str(float(parsed[0]) if isinstance(parsed, list) else float(parsed)))
        except Exception:
            pass
        self.explainer = shap.TreeExplainer(
            booster,
            data=X_background[idx],
            model_output="probability",
        )
        return self

    def explain_global(self, X: np.ndarray) -> pd.DataFrame:
        n = min(SHAP_EXPLAIN_SAMPLES, len(X))
        idx = np.random.default_rng(RANDOM_SEED).choice(len(X), n, replace=False)
        sv = self.explainer.shap_values(X[idx])
        if isinstance(sv, list):
            sv = sv[1]  # positive class
        self.shap_values = sv
        importance = np.abs(sv).mean(axis=0)
        return (
            pd.DataFrame({"feature": self.feature_names, "mean_shap": importance})
              .sort_values("mean_shap", ascending=False)
              .reset_index(drop=True)
        )

    def explain_instance(self, x: np.ndarray) -> pd.DataFrame:
        if x.ndim == 1:
            x = x.reshape(1, -1)
        sv = self.explainer.shap_values(x)
        if isinstance(sv, list):
            sv = sv[1]
        sv = sv[0]
        df = pd.DataFrame({
            "feature":    self.feature_names,
            "shap_value": sv,
            "abs_shap":   np.abs(sv),
        }).sort_values("abs_shap", ascending=False)
        df["direction"]    = df["shap_value"].apply(lambda v: "↑ increases churn" if v > 0 else "↓ decreases churn")
        df["contribution"] = (df["abs_shap"] / df["abs_shap"].sum() * 100).round(1)
        return df.reset_index(drop=True)

    def top_churn_drivers(self, X: np.ndarray, top_k: int = 10) -> pd.DataFrame:
        """Features most responsible for elevated churn risk."""
        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        pos_shap = np.where(sv > 0, sv, 0)
        mean_pos = pos_shap.mean(axis=0)
        df = pd.DataFrame({
            "feature":           self.feature_names,
            "avg_positive_shap": mean_pos,
        }).sort_values("avg_positive_shap", ascending=False).head(top_k)
        df["impact_pct"] = (df["avg_positive_shap"] /
                            df["avg_positive_shap"].sum() * 100).round(1)
        return df.reset_index(drop=True)


# ── Root cause analysis ───────────────────────────────────────────────────────

def root_cause_analysis(
    df: pd.DataFrame,
    qoe_explainer: QoEExplainer,
    churn_explainer: ChurnExplainer,
    feature_cols: List[str],
    top_k: int = 8,
) -> Dict[str, pd.DataFrame]:
    """
    Aggregate today's root causes for QoE degradation and churn risk.

    Returns dict with keys: 'qoe_drivers', 'churn_drivers', 'combined'.
    """
    X = df[feature_cols].values

    qoe_drivers   = qoe_explainer.top_degradation_drivers(X, top_k)
    churn_drivers = churn_explainer.top_churn_drivers(X, top_k)

    # Combined ranking: normalized sum of SHAP magnitudes
    qoe_imp   = qoe_explainer.explain_global(X).set_index("feature")["mean_shap"]
    churn_imp = churn_explainer.explain_global(X).set_index("feature")["mean_shap"]

    combined = pd.DataFrame({
        "qoe_shap":   qoe_imp,
        "churn_shap": churn_imp,
    }).fillna(0)
    combined["combined_score"] = (
        combined["qoe_shap"]   / combined["qoe_shap"].max() * 0.5
        + combined["churn_shap"] / combined["churn_shap"].max() * 0.5
    )
    combined = combined.sort_values("combined_score", ascending=False).head(top_k).reset_index()

    return {
        "qoe_drivers":   qoe_drivers,
        "churn_drivers": churn_drivers,
        "combined":      combined,
    }


# ── Persistence ───────────────────────────────────────────────────────────────

def build_and_save_explainers(
    df_eng: pd.DataFrame,
    feature_cols: List[str],
    save_dir: Path = MODELS_DIR,
) -> Tuple[QoEExplainer, ChurnExplainer]:
    """Build explainers from loaded XGBoost models and save SHAP values."""
    qoe_xgb   = joblib.load(save_dir / "qoe_xgb.pkl")
    churn_xgb = joblib.load(save_dir / "churn_xgb.pkl")

    X = df_eng[feature_cols].values

    qoe_exp = QoEExplainer(qoe_xgb, feature_cols)
    qoe_exp.fit(X)
    qoe_global = qoe_exp.explain_global(X)

    churn_exp = ChurnExplainer(churn_xgb, feature_cols)
    churn_exp.fit(X)
    churn_global = churn_exp.explain_global(X)

    qoe_global.to_parquet(save_dir / "shap_qoe_global.parquet", index=False)
    churn_global.to_parquet(save_dir / "shap_churn_global.parquet", index=False)

    if qoe_exp.shap_values is not None:
        n = min(SHAP_EXPLAIN_SAMPLES, len(X))
        pd.DataFrame(
            qoe_exp.shap_values[:n], columns=feature_cols
        ).to_parquet(save_dir / "shap_qoe_values.parquet", index=False)

    if churn_exp.shap_values is not None:
        pd.DataFrame(
            churn_exp.shap_values[:n], columns=feature_cols
        ).to_parquet(save_dir / "shap_churn_values.parquet", index=False)

    joblib.dump(qoe_exp,   save_dir / "qoe_explainer.pkl")
    joblib.dump(churn_exp, save_dir / "churn_explainer.pkl")

    logger.info("SHAP explainers saved.")
    return qoe_exp, churn_exp


def load_explainers(
    save_dir: Path = MODELS_DIR,
) -> Tuple[QoEExplainer, ChurnExplainer]:
    return (
        joblib.load(save_dir / "qoe_explainer.pkl"),
        joblib.load(save_dir / "churn_explainer.pkl"),
    )