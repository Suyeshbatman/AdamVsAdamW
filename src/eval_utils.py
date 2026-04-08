from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F

# -------- Regression --------
def rmse(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    y_true = y_true.reshape_as(y_pred).to(y_pred.dtype)
    return torch.sqrt(F.mse_loss(y_pred, y_true)).item()

def mae(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    y_true = y_true.reshape_as(y_pred).to(y_pred.dtype)
    return F.l1_loss(y_pred, y_true).item()

# -------- Classification --------
def accuracy(y_true: torch.Tensor, y_pred_labels: torch.Tensor) -> float:
    """
    y_true: (N,) int labels
    y_pred_labels: (N,) int labels
    """
    return (y_true.long() == y_pred_labels.long()).float().mean().item()

def binary_probs_to_labels(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """
    logits: (N,1) raw scores
    returns: (N,) in {0,1}
    """
    probs = torch.sigmoid(logits)
    return (probs >= threshold).long().view(-1)

def multiclass_logits_to_labels(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: (N,K)
    returns: (N,) in {0..K-1}
    """
    return torch.argmax(logits, dim=1)

# -------- Early stopping --------
@dataclass
class EarlyStopper:
    patience: int = 5
    min_delta: float = 0.0
    best: float = float("inf")
    count: int = 0
    stopped: bool = False

    def step(self, current: float) -> bool:
        """
        Returns True if training should stop.
        Tracks the *minimum* quantity (e.g., validation loss).
        """
        if current < self.best - self.min_delta:
            self.best = current
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.stopped = True
        return self.stopped
