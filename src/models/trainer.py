"""
Model training orchestration.

Trains:
  1. QoE LSTM      — sequence-based QoE score + class prediction
  2. Churn LSTM    — sequence-based churn probability
  3. QoE XGBoost   — tabular QoE regression
  4. Churn XGBoost — tabular churn classification

All artifacts saved to models/saved/.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, TensorDataset

from config import (
    BATCH_SIZE, EARLY_STOP_PATIENCE, LEARNING_RATE, MODELS_DIR,
    NUM_EPOCHS, RANDOM_SEED, SEQUENCE_LEN,
    LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT, ATTENTION_HEADS,
)
from src.features.engineering import (
    build_sequences, get_feature_columns, run_feature_pipeline,
)
from src.models.lstm_model import (
    ChurnLSTM, QoELSTM, QoELoss, count_parameters, score_to_class,
)
from src.models.xgboost_model import (
    ChurnXGBoost, QoEXGBoost, split_dataset,
)

logger = logging.getLogger(__name__)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ── Torch Dataset helpers ─────────────────────────────────────────────────────

def arrays_to_loader(
    X: np.ndarray,
    y_qoe: np.ndarray,
    y_churn: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y_qoe),
        torch.from_numpy(y_churn),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False)


# ── LSTM training loop ────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int = EARLY_STOP_PATIENCE, min_delta: float = 1e-4):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best      = None

    def __call__(self, val_loss: float) -> bool:
        if self.best is None or val_loss < self.best - self.min_delta:
            self.best   = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


def train_qoe_lstm(
    X_train: np.ndarray,
    y_qoe_train: np.ndarray,
    X_val: np.ndarray,
    y_qoe_val: np.ndarray,
    input_size: int,
    device: torch.device,
    save_path: Path,
    epochs: int = NUM_EPOCHS,
) -> Tuple[QoELSTM, List[dict]]:
    model = QoELSTM(
        input_size=input_size,
        hidden_size=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        dropout=LSTM_DROPOUT,
        num_heads=ATTENTION_HEADS,
    ).to(device)
    logger.info(f"QoE LSTM parameters: {count_parameters(model):,}")

    y_class_train = score_to_class(torch.from_numpy(y_qoe_train)).numpy()
    y_class_val   = score_to_class(torch.from_numpy(y_qoe_val)).numpy()

    # Dummy churn arrays (not used in QoE training)
    y_churn_dummy_train = np.zeros_like(y_qoe_train)
    y_churn_dummy_val   = np.zeros_like(y_qoe_val)

    train_loader = arrays_to_loader(X_train, y_qoe_train, y_churn_dummy_train, BATCH_SIZE)
    val_loader   = arrays_to_loader(X_val,   y_qoe_val,   y_churn_dummy_val,   BATCH_SIZE, shuffle=False)

    criterion = QoELoss(alpha=0.6, beta=0.4)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = OneCycleLR(optimizer, max_lr=LEARNING_RATE * 10, epochs=epochs,
                           steps_per_epoch=len(train_loader))
    stopper   = EarlyStopping()
    history   = []
    best_val  = float("inf")

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for X_b, y_score_b, _ in train_loader:
            X_b       = X_b.to(device)
            y_score_b = y_score_b.to(device)
            y_cls_b   = score_to_class(y_score_b).to(device)

            optimizer.zero_grad()
            pred_score, pred_logits = model(X_b)
            loss = criterion(pred_score, y_score_b, pred_logits, y_cls_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_b, y_score_b, _ in val_loader:
                X_b       = X_b.to(device)
                y_score_b = y_score_b.to(device)
                y_cls_b   = score_to_class(y_score_b).to(device)
                pred_score, pred_logits = model(X_b)
                loss = criterion(pred_score, y_score_b, pred_logits, y_cls_b)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 10 == 0:
            logger.info(f"[QoE LSTM] Epoch {epoch+1}/{epochs}  train={train_loss:.4f}  val={val_loss:.4f}")

        if stopper(val_loss):
            logger.info(f"[QoE LSTM] Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, history


def train_churn_lstm(
    X_train: np.ndarray,
    y_churn_train: np.ndarray,
    X_val: np.ndarray,
    y_churn_val: np.ndarray,
    input_size: int,
    device: torch.device,
    save_path: Path,
    epochs: int = NUM_EPOCHS,
) -> Tuple[ChurnLSTM, List[dict]]:
    model = ChurnLSTM(
        input_size=input_size,
        hidden_size=LSTM_HIDDEN,
        num_layers=LSTM_LAYERS,
        dropout=LSTM_DROPOUT,
        num_heads=ATTENTION_HEADS,
    ).to(device)
    logger.info(f"Churn LSTM parameters: {count_parameters(model):,}")

    y_dummy = np.zeros_like(y_churn_train)
    train_loader = arrays_to_loader(X_train, y_dummy, y_churn_train, BATCH_SIZE)
    val_loader   = arrays_to_loader(X_val,   np.zeros_like(y_churn_val), y_churn_val, BATCH_SIZE, shuffle=False)

    # Weighted BCE for class imbalance
    pos_weight = torch.tensor(
        [(len(y_churn_train) - y_churn_train.sum()) / max(y_churn_train.sum(), 1)]
    ).to(device)
    criterion = nn.BCELoss()
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = OneCycleLR(optimizer, max_lr=LEARNING_RATE * 10, epochs=epochs,
                           steps_per_epoch=len(train_loader))
    stopper   = EarlyStopping()
    history   = []
    best_val  = float("inf")

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for X_b, _, y_churn_b in train_loader:
            X_b       = X_b.to(device)
            y_churn_b = y_churn_b.to(device)
            optimizer.zero_grad()
            pred = model(X_b)
            loss = criterion(pred, y_churn_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_b, _, y_churn_b in val_loader:
                pred = model(X_b.to(device))
                loss = criterion(pred, y_churn_b.to(device))
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 10 == 0:
            logger.info(f"[Churn LSTM] Epoch {epoch+1}/{epochs}  train={train_loss:.4f}  val={val_loss:.4f}")

        if stopper(val_loss):
            logger.info(f"[Churn LSTM] Early stop at epoch {epoch+1}")
            break

    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, history


# ── Master trainer ────────────────────────────────────────────────────────────

class ModelTrainer:
    """
    Orchestrates full training pipeline:
    1. Feature engineering
    2. Train/val/test split
    3. Train all 4 models
    4. Persist artifacts
    """

    def __init__(self, save_dir: Path = MODELS_DIR):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Trainer using device: {self.device}")

        # Populated after training
        self.qoe_lstm:   Optional[QoELSTM]    = None
        self.churn_lstm: Optional[ChurnLSTM]  = None
        self.qoe_xgb:   Optional[QoEXGBoost]  = None
        self.churn_xgb: Optional[ChurnXGBoost]= None
        self.feature_cols: List[str]           = []
        self.scaler = None
        self.encoders = None

    def train(self, df: pd.DataFrame, verbose: bool = True) -> Dict[str, dict]:
        if verbose:
            print("\n── Feature Engineering ──────────────────────────────")
        df_eng, encoders, scaler = run_feature_pipeline(df, fit_scaler=True)
        self.encoders    = encoders
        self.scaler      = scaler
        self.feature_cols = get_feature_columns(df_eng)

        if verbose:
            print(f"  Features: {len(self.feature_cols)}")

        # ── Persist scaler/encoders ───────────────────────────────────────
        joblib.dump(scaler,   self.save_dir / "scaler.pkl")
        joblib.dump(encoders, self.save_dir / "encoders.pkl")
        joblib.dump(self.feature_cols, self.save_dir / "feature_cols.pkl")

        # ── Build sequences for LSTM ──────────────────────────────────────
        if verbose:
            print("── Building LSTM sequences ───────────────────────────")
        X_seq, y_qoe_seq, y_churn_seq = build_sequences(
            df_eng, self.feature_cols
        )
        input_size = X_seq.shape[2]
        if verbose:
            print(f"  Sequences: {len(X_seq):,}  Shape: {X_seq.shape}")

        # Train/val/test split
        n = len(X_seq)
        n_test = int(n * 0.10)
        n_val  = int(n * 0.15)
        idx    = np.random.default_rng(RANDOM_SEED).permutation(n)
        test_idx  = idx[:n_test]
        val_idx   = idx[n_test:n_test + n_val]
        train_idx = idx[n_test + n_val:]

        X_tr,  X_va,  X_te  = X_seq[train_idx],  X_seq[val_idx],  X_seq[test_idx]
        y_qtr, y_qva, y_qte = y_qoe_seq[train_idx], y_qoe_seq[val_idx], y_qoe_seq[test_idx]
        y_ctr, y_cva, y_cte = y_churn_seq[train_idx], y_churn_seq[val_idx], y_churn_seq[test_idx]

        # ── Train QoE LSTM ────────────────────────────────────────────────
        if verbose:
            print("── Training QoE LSTM ─────────────────────────────────")
        t0 = time.time()
        self.qoe_lstm, qoe_lstm_hist = train_qoe_lstm(
            X_tr, y_qtr, X_va, y_qva, input_size, self.device,
            self.save_dir / "qoe_lstm.pt",
        )
        if verbose:
            print(f"  Done in {time.time()-t0:.1f}s")

        # ── Train Churn LSTM ──────────────────────────────────────────────
        if verbose:
            print("── Training Churn LSTM ───────────────────────────────")
        t0 = time.time()
        self.churn_lstm, churn_lstm_hist = train_churn_lstm(
            X_tr, y_ctr, X_va, y_cva, input_size, self.device,
            self.save_dir / "churn_lstm.pt",
        )
        if verbose:
            print(f"  Done in {time.time()-t0:.1f}s")

        # ── XGBoost (tabular) ─────────────────────────────────────────────
        X_tab = df_eng[self.feature_cols].values
        y_qoe_tab   = df["qoe_score"].values
        y_churn_tab = df["churn_label"].values

        X_tr_t, X_va_t, X_te_t, y_qtr_t, y_qva_t, y_qte_t = split_dataset(X_tab, y_qoe_tab)
        _, _, _, y_ctr_t, y_cva_t, y_cte_t = split_dataset(X_tab, y_churn_tab)

        if verbose:
            print("── Training QoE XGBoost ──────────────────────────────")
        self.qoe_xgb = QoEXGBoost()
        self.qoe_xgb.fit(X_tr_t, y_qtr_t, X_va_t, y_qva_t, self.feature_cols)
        joblib.dump(self.qoe_xgb, self.save_dir / "qoe_xgb.pkl")

        if verbose:
            print("── Training Churn XGBoost ────────────────────────────")
        self.churn_xgb = ChurnXGBoost()
        self.churn_xgb.fit(X_tr_t, y_ctr_t, X_va_t, y_cva_t, self.feature_cols)
        joblib.dump(self.churn_xgb, self.save_dir / "churn_xgb.pkl")

        # ── Evaluate ──────────────────────────────────────────────────────
        metrics = {
            "qoe_xgb":   self.qoe_xgb.evaluate(X_te_t, y_qte_t),
            "churn_xgb": self.churn_xgb.evaluate(X_te_t, y_cte_t),
        }

        if verbose:
            print("\n── Test Metrics ──────────────────────────────────────")
            for name, m in metrics.items():
                print(f"  {name}: {m}")

        # Save training history
        pd.DataFrame(qoe_lstm_hist).to_csv(self.save_dir / "qoe_lstm_history.csv", index=False)
        pd.DataFrame(churn_lstm_hist).to_csv(self.save_dir / "churn_lstm_history.csv", index=False)
        joblib.dump(metrics, self.save_dir / "test_metrics.pkl")

        return metrics

    def generate_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run inference on the full dataset and attach predictions."""
        df = df.copy()
        df_eng, _, _ = run_feature_pipeline(df, fit_scaler=False, scaler=self.scaler)

        X_tab = df_eng[self.feature_cols].values

        # XGBoost predictions (available for every row)
        df["pred_qoe_score_xgb"]       = np.clip(self.qoe_xgb.predict(X_tab), 1, 5)
        df["pred_churn_prob_xgb"]       = self.churn_xgb.predict_proba(X_tab)
        df["pred_churn_label_xgb"]      = self.churn_xgb.predict(X_tab)

        # LSTM predictions (available from row seq_len onward per user)
        X_seq, _, _ = build_sequences(df_eng, self.feature_cols)
        self.qoe_lstm.eval()
        self.churn_lstm.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_seq).to(self.device)
            qoe_preds, _ = self.qoe_lstm(X_tensor)
            churn_preds  = self.churn_lstm(X_tensor)
        df_preds_lstm = pd.DataFrame({
            "pred_qoe_score_lstm":  qoe_preds.cpu().numpy(),
            "pred_churn_prob_lstm": churn_preds.cpu().numpy(),
        })
        # Align (LSTM preds are shorter; pad with NaN)
        df = df.reset_index(drop=True)
        df.loc[df.index[-len(df_preds_lstm):], df_preds_lstm.columns] = df_preds_lstm.values

        return df


def load_models(save_dir: Path = MODELS_DIR) -> ModelTrainer:
    """Load persisted artifacts into a ModelTrainer instance."""
    trainer           = ModelTrainer(save_dir)
    trainer.scaler    = joblib.load(save_dir / "scaler.pkl")
    trainer.encoders  = joblib.load(save_dir / "encoders.pkl")
    trainer.feature_cols = joblib.load(save_dir / "feature_cols.pkl")
    trainer.qoe_xgb   = joblib.load(save_dir / "qoe_xgb.pkl")
    trainer.churn_xgb = joblib.load(save_dir / "churn_xgb.pkl")

    input_size = len(trainer.feature_cols)

    trainer.qoe_lstm = QoELSTM(input_size, LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT, ATTENTION_HEADS)
    trainer.qoe_lstm.load_state_dict(
        torch.load(save_dir / "qoe_lstm.pt", map_location=trainer.device)
    )
    trainer.qoe_lstm.to(trainer.device).eval()

    trainer.churn_lstm = ChurnLSTM(input_size, LSTM_HIDDEN, LSTM_LAYERS, LSTM_DROPOUT, ATTENTION_HEADS)
    trainer.churn_lstm.load_state_dict(
        torch.load(save_dir / "churn_lstm.pt", map_location=trainer.device)
    )
    trainer.churn_lstm.to(trainer.device).eval()

    return trainer
