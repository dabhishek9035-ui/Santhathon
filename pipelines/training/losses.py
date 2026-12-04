"""Loss functions for imbalanced multi-class skin lesion classification.

Includes:
- Class-Weighted Cross-Entropy (with optional label smoothing)
- Multi-class Focal Loss (class-weighted)
- Class-Balanced Focal Loss (Cui et al., CVPR 2019 — effective number of samples)
- Logit-Adjusted Cross-Entropy Loss (Menon et al., ICLR 2021 — imbalance-aware fine-tuning)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional per-class alpha weights and label smoothing."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_term = (1.0 - pt) ** self.gamma

        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * focal_term * ce_loss
        else:
            loss = focal_term * ce_loss

        return loss.mean()


class ClassBalancedFocalLoss(nn.Module):
    """Class-Balanced Focal Loss using the Effective Number of Samples (Cui et al.)."""

    def __init__(
        self,
        class_counts: np.ndarray | list[int],
        beta: float = 0.9999,
        gamma: float = 2.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-12)
        weights = weights / weights.sum() * len(counts)
        self.focal = FocalLoss(
            alpha=torch.tensor(weights, dtype=torch.float32),
            gamma=gamma,
            label_smoothing=label_smoothing,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.focal(logits, targets)


class LogitAdjustedLoss(nn.Module):
    """Imbalance-aware Logit-Adjusted Cross-Entropy Loss (Menon et al., ICLR 2021).

    Adds tau * log(class_prior) to logits during training so rare classes (e.g. mel, df, vasc)
    receive a larger decision margin without destabilizing gradients.
    """

    def __init__(
        self,
        class_counts: np.ndarray | list[int],
        tau: float = 1.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
        priors = counts / counts.sum()
        adjustment = tau * np.log(np.clip(priors, 1e-12, 1.0))
        self.register_buffer("logit_adjustment", torch.tensor(adjustment, dtype=torch.float32))
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adjusted_logits = logits + self.logit_adjustment
        return F.cross_entropy(
            adjusted_logits,
            targets,
            label_smoothing=self.label_smoothing,
        )


def compute_inverse_freq_weights(class_counts: np.ndarray | list[int]) -> torch.Tensor:
    """Compute normalized inverse-frequency weights for class-weighted CE / Focal loss."""
    counts = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_loss(
    loss_name: str,
    class_counts: np.ndarray | list[int],
    device: torch.device,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
    logit_adjust_tau: float = 1.0,
    cb_beta: float = 0.9999,
) -> nn.Module:
    """Factory for Stage 1 (weighted_ce / focal) and Stage 2 (logit_adjusted / cb_focal) losses."""
    name = loss_name.strip().lower()
    if name == "weighted_ce":
        weights = compute_inverse_freq_weights(class_counts).to(device)
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)
    if name == "focal":
        weights = compute_inverse_freq_weights(class_counts)
        return FocalLoss(
            alpha=weights,
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
        ).to(device)
    if name == "cb_focal":
        return ClassBalancedFocalLoss(
            class_counts=class_counts,
            beta=cb_beta,
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
        ).to(device)
    if name == "logit_adjusted":
        return LogitAdjustedLoss(
            class_counts=class_counts,
            tau=logit_adjust_tau,
            label_smoothing=label_smoothing,
        ).to(device)
    raise ValueError(
        f"Unsupported loss '{loss_name}'. Choose from: weighted_ce, focal, cb_focal, logit_adjusted."
    )
