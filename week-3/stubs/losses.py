"""Week 3 Stub 2: Numerically stable Focal Loss & Stage 2 combined objective."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass(frozen=True)
class FocalLossConfig:
    """Hyperparameters for Stage 2 supervised anomaly fine-tuning (Config E & F)."""

    gamma: float = 2.0
    alpha: float = 0.75
    aux_link_weight: float = 0.1
    backbone_lr_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.gamma < 0.0:
            raise ValueError("Focal loss gamma must be >= 0.")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("Focal loss alpha must lie strictly in (0, 1).")
        if self.aux_link_weight < 0.0:
            raise ValueError("aux_link_weight must be >= 0.")
        if not (0.0 < self.backbone_lr_scale <= 1.0):
            raise ValueError("backbone_lr_scale must lie in (0, 1].")


def focal_loss_from_logits_np(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> float | np.ndarray:
    """Numerically stable binary Focal Loss computed directly from raw logits.

    Formula:
        bce = max(z, 0) - z * y + log(1 + exp(-|z|))
        p_t = exp(-bce)
        loss = alpha_t * (1 - p_t)^gamma * bce
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if z.shape != y.shape:
        raise ValueError(f"Shape mismatch: logits {z.shape} vs targets {y.shape}.")

    bce = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    p_t = np.exp(-bce)
    alpha_t = np.where(y > 0.5, alpha, 1.0 - alpha)
    loss = alpha_t * np.power(1.0 - p_t, gamma) * bce

    if reduction == "none":
        return loss
    if reduction == "sum":
        return float(loss.sum())
    if reduction == "mean":
        return float(loss.mean())
    raise ValueError(f"Unsupported reduction: {reduction!r}")


def build_torch_focal_loss(config: FocalLossConfig | None = None) -> Any:
    """Construct a PyTorch ``nn.Module`` implementing log-space binary Focal Loss.

    Must match ``focal_loss_from_logits_np`` numerically using
    ``torch.nn.functional.binary_cross_entropy_with_logits(..., reduction="none")``.
    """
    raise NotImplementedError(
        "Implement build_torch_focal_loss in PyTorch matching focal_loss_from_logits_np."
    )


def compute_stage2_loss(
    anomaly_logits: Any,
    anomaly_targets: Any,
    *,
    focal_loss_fn: Any,
    link_pred_loss: Any | None = None,
    aux_link_weight: float = 0.1,
) -> Any:
    """Combine Stage 2 Focal Loss with optional auxiliary link-prediction loss."""
    raise NotImplementedError(
        "Implement compute_stage2_loss: focal_loss + aux_link_weight * link_pred_loss."
    )
