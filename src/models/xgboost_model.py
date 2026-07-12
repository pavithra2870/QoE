"""
XGBoost models for QoE and churn prediction.

Acts as a fast, explainable baseline that complements the LSTM.
Uses the full engineered feature set (tabular, no sequences).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    mean_absolute_error, mean_squared_error, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import xgboost as xgb

from config import XGB_PARAMS, TEST_SPLIT, VAL_SPLIT, RANDOM_SEED

warnings.filterwarnings("ignore")


class QoEXGBoost:
    """
    XGBoost regressor for QoE score (1–5) with evaluation helpers.
    """

    def __init__(self, params: dict | None = None):
        p = {**XGB_PARAMS}
        p.update({"objective": "reg:squarederror", "eval_metric": "rmse"})
        if params:
            p.update(params)
        p.pop("use_label_encoder", None)
        self.model  = xgb.XGBRegressor(**p)
        self.params = p
        self.feature_names: List[str] = []

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: List[str] | None = None,
    ) -> "QoEXGBoost":
        if feature_names:
            self.feature_names = feature_names

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict(X), 1.0, 5.0)

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict(X)
        classes = np.full(len(scores), "poor", dtype=object)
        classes[scores >= 2.5] = "medium"
        classes[scores >= 3.5] = "good"
        return classes

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        preds = self.predict(X)
        return {
            "rmse": float(np.sqrt(mean_squared_error(y, preds))),
            "mae":  float(mean_absolute_error(y, preds)),
            "r2":   float(1 - np.sum((y - preds) ** 2) / np.sum((y - y.mean()) ** 2)),
        }

    def get_feature_importance(self) -> pd.Series:
        imp = self.model.feature_importances_
        names = self.feature_names or [f"f{i}" for i in range(len(imp))]
        return pd.Series(imp, index=names).sort_values(ascending=False)


class ChurnXGBoost:
    """
    XGBoost binary classifier for churn prediction.
    Supports probability output and threshold tuning.
    """

    def __init__(self, params: dict | None = None):
        p = {**XGB_PARAMS}
        p.update({"objective": "binary:logistic", "eval_metric": "auc"})
        if params:
            p.update(params)
        p.pop("use_label_encoder", None)
        self.model         = xgb.XGBClassifier(**p)
        self.params        = p
        self.feature_names: List[str] = []
        self.threshold     = 0.5

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: List[str] | None = None,
    ) -> "ChurnXGBoost":
        if feature_names:
            self.feature_names = feature_names

        # Handle class imbalance
        pos = y_train.sum()
        neg = len(y_train) - pos
        scale_pos_weight = neg / max(pos, 1)
        self.model.set_params(scale_pos_weight=scale_pos_weight)

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        # Calibrate threshold on validation set
        val_probs = self.predict_proba(X_val)
        self.threshold = self._optimal_threshold(y_val, val_probs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float | None = None) -> np.ndarray:
        t = threshold if threshold is not None else self.threshold
        return (self.predict_proba(X) >= t).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        probs  = self.predict_proba(X)
        preds  = self.predict(X)
        auc    = roc_auc_score(y, probs) if len(np.unique(y)) > 1 else 0.5
        return {
            "auc":       float(auc),
            "accuracy":  float(accuracy_score(y, preds)),
            "f1":        float(f1_score(y, preds, zero_division=0)),
            "threshold": float(self.threshold),
        }

    def get_feature_importance(self) -> pd.Series:
        imp   = self.model.feature_importances_
        names = self.feature_names or [f"f{i}" for i in range(len(imp))]
        return pd.Series(imp, index=names).sort_values(ascending=False)

    @staticmethod
    def _optimal_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
        """F1-optimal threshold search."""
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.3, 0.8, 0.05):
            preds = (probs >= t).astype(int)
            f1 = f1_score(y_true, preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        return float(best_t)


# ── Dataset splitter ──────────────────────────────────────────────────────────

def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = VAL_SPLIT,
    test_size: float = TEST_SPLIT,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, ...]:
    """Returns (X_train, X_val, X_test, y_train, y_val, y_test)."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr,
        test_size=val_size / (1 - test_size),
        random_state=seed,
    )
    return X_tr, X_va, X_te, y_tr, y_va, y_te
