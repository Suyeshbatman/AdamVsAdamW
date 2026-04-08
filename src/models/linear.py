from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearRegressionModel(nn.Module):
    """
    Linear regression with MSE loss.
    y_pred = X @ W^T + b
    """
    def __init__(self, in_features: int, out_features: int = 1, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    @staticmethod
    def loss_fn(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # target shape: (N, 1) or (N,)
        target = target.reshape_as(pred).to(pred.dtype)
        return F.mse_loss(pred, target)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(x)


class LogisticRegressionModel(nn.Module):
    """
    Logistic regression.
    - Binary: out_features = 1, BCEWithLogits
    - Multiclass: out_features = K, CrossEntropy
    """
    def __init__(self, in_features: int, num_classes: int = 2, bias: bool = True):
        super().__init__()
        if num_classes <= 2:
            # binary: single logit
            self.linear = nn.Linear(in_features, 1, bias=bias)
            self.num_classes = 2
        else:
            # multiclass: K logits
            self.linear = nn.Linear(in_features, num_classes, bias=bias)
            self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def loss_fn(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 2:
            # target expected shape (N,) in {0,1}; BCEWithLogits handles logits directly
            target = target.float().view(-1, 1)
            return F.binary_cross_entropy_with_logits(logits, target)
        else:
            # target expected shape (N,) with class indices 0..K-1
            return F.cross_entropy(logits, target.long())

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        logits = self.forward(x)
        if self.num_classes == 2:
            probs = torch.sigmoid(logits)
            return (probs >= 0.5).long().view(-1)  # class {0,1}
        else:
            return torch.argmax(logits, dim=1)
