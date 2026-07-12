"""
PyTorch LSTM models for QoE prediction and churn prediction.

Architecture
────────────
• Stacked bidirectional LSTM with residual connections
• Multi-head self-attention on LSTM outputs
• Dual-head design (optional): shared LSTM → separate QoE / churn heads
• Separate single-task models also exposed for independent training
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Attention ─────────────────────────────────────────────────────────────────

class TemporalAttention(nn.Module):
    """Scaled dot-product attention over the LSTM sequence dimension."""

    def __init__(self, hidden_size: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, hidden)
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)


# ── LSTM backbone ─────────────────────────────────────────────────────────────

class LSTMBackbone(nn.Module):
    """
    Stacked LSTM with optional bidirectionality and residual projection.
    Outputs the attended representation of the last time step.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
        bidirectional: bool = False,
        num_heads: int = 4,
    ):
        super().__init__()
        self.hidden_size   = hidden_size
        self.bidirectional = bidirectional
        self.direction     = 2 if bidirectional else 1
        out_size           = hidden_size * self.direction

        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        # Reduce bidirectional output back to hidden_size for attention
        self.dir_proj = (
            nn.Linear(out_size, hidden_size) if bidirectional else nn.Identity()
        )

        self.attention  = TemporalAttention(hidden_size, num_heads)
        self.output_norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, input_size) → (batch, hidden_size)"""
        x    = self.input_proj(x)               # (B, T, H)
        out, _ = self.lstm(x)                   # (B, T, H*d)
        out  = self.dir_proj(out)               # (B, T, H)
        out  = self.attention(out)              # (B, T, H)
        last = out[:, -1, :]                    # (B, H)
        return self.output_norm(last)


# ── Task heads ────────────────────────────────────────────────────────────────

class RegressionHead(nn.Module):
    """Outputs a continuous value in [lo, hi] using sigmoid scaling."""

    def __init__(self, hidden_size: int, lo: float = 1.0, hi: float = 5.0):
        super().__init__()
        self.lo = lo
        self.hi = hi
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) * (self.hi - self.lo) + self.lo


class ClassificationHead(nn.Module):
    """Multi-class logit output."""

    def __init__(self, hidden_size: int, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BinaryHead(nn.Module):
    """Binary classification — outputs probability in [0, 1]."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ── QoE LSTM ──────────────────────────────────────────────────────────────────

class QoELSTM(nn.Module):
    """
    Predicts both QoE score (regression, 1-5) and QoE class (3-class).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
        num_heads: int = 4,
    ):
        super().__init__()
        self.backbone   = LSTMBackbone(input_size, hidden_size, num_layers, dropout, num_heads=num_heads)
        self.score_head = RegressionHead(hidden_size, lo=1.0, hi=5.0)
        self.class_head = ClassificationHead(hidden_size, num_classes=3)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (qoe_score: B, qoe_logits: B×3)"""
        feat = self.backbone(x)
        return self.score_head(feat).squeeze(-1), self.class_head(feat)


# ── Churn LSTM ────────────────────────────────────────────────────────────────

class ChurnLSTM(nn.Module):
    """
    Predicts churn probability using sequence of sessions.
    Uses bidirectional LSTM to capture both historical and local patterns.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
        num_heads: int = 4,
    ):
        super().__init__()
        self.backbone   = LSTMBackbone(
            input_size, hidden_size, num_layers, dropout,
            bidirectional=True, num_heads=num_heads,
        )
        self.churn_head = BinaryHead(hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns churn probability: (B,)"""
        feat = self.backbone(x)
        return self.churn_head(feat)


# ── Dual-task LSTM ────────────────────────────────────────────────────────────

class DualTaskLSTM(nn.Module):
    """
    Single shared LSTM backbone → simultaneous QoE + churn prediction.
    Training objective: α * L_qoe + β * L_churn.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
        num_heads: int = 4,
    ):
        super().__init__()
        self.backbone   = LSTMBackbone(input_size, hidden_size, num_layers, dropout, num_heads=num_heads)
        self.score_head = RegressionHead(hidden_size, lo=1.0, hi=5.0)
        self.class_head = ClassificationHead(hidden_size, num_classes=3)
        self.churn_head = BinaryHead(hidden_size)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (qoe_score, qoe_logits, churn_prob)"""
        feat        = self.backbone(x)
        qoe_score   = self.score_head(feat).squeeze(-1)
        qoe_logits  = self.class_head(feat)
        churn_prob  = self.churn_head(feat)
        return qoe_score, qoe_logits, churn_prob


# ── Loss utilities ────────────────────────────────────────────────────────────

class QoELoss(nn.Module):
    """Combined MSE (score) + CrossEntropy (class) loss."""

    def __init__(self, alpha: float = 0.6, beta: float = 0.4):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.mse   = nn.MSELoss()
        self.ce    = nn.CrossEntropyLoss()

    def forward(
        self,
        pred_score: torch.Tensor,
        true_score: torch.Tensor,
        pred_logits: torch.Tensor,
        true_class: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.alpha * self.mse(pred_score, true_score)
            + self.beta * self.ce(pred_logits, true_class)
        )


def score_to_class(scores: torch.Tensor) -> torch.Tensor:
    """Convert continuous QoE score to class index (0=good,1=medium,2=poor)."""
    classes = torch.full_like(scores, 2, dtype=torch.long)
    classes[scores >= 3.5] = 0
    classes[(scores >= 2.5) & (scores < 3.5)] = 1
    return classes


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
