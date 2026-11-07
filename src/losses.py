"""Losses for binary water segmentation that ignore NoData (-1) pixels.

Dice is computed over the whole batch (not per image), which keeps it stable on
chips with little or no water and counters the class imbalance; BCE keeps the
per-pixel gradients well behaved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare(logits: torch.Tensor, target: torch.Tensor, ignore_index: int):
    if logits.ndim == 4 and logits.shape[1] == 1:
        logits = logits[:, 0]
    if logits.shape != target.shape:
        raise ValueError(f"logits shape {tuple(logits.shape)} != target shape {tuple(target.shape)}")
    # Always compute the loss in float32: under CUDA mixed precision the logits are float16,
    # and Dice sums over ~1M pixels per batch would overflow float16 (max ~65k).
    logits = logits.float()
    valid = (target != ignore_index).to(logits.dtype)
    target = (target == 1).to(logits.dtype)
    return logits, target, valid


class MaskedBCEWithLogits(nn.Module):
    def __init__(self, ignore_index: int = -1):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, target, valid = _prepare(logits, target, self.ignore_index)
        per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        # A batch with no valid pixels contributes 0 (but keeps the graph connected)
        return (per_pixel * valid).sum() / valid.sum().clamp_min(1.0)


class MaskedDiceLoss(nn.Module):
    def __init__(self, ignore_index: int = -1, smooth: float = 1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, target, valid = _prepare(logits, target, self.ignore_index)
        probs = torch.sigmoid(logits) * valid
        target = target * valid
        intersection = (probs * target).sum()
        denom = probs.sum() + target.sum()
        return 1.0 - (2.0 * intersection + self.smooth) / (denom + self.smooth)


class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, ignore_index: int = -1):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = MaskedBCEWithLogits(ignore_index)
        self.dice = MaskedDiceLoss(ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, target) + self.dice_weight * self.dice(logits, target)


def build_loss(cfg: dict) -> nn.Module:
    loss_cfg = cfg["loss"]
    return DiceBCELoss(
        bce_weight=loss_cfg.get("bce_weight", 0.5),
        dice_weight=loss_cfg.get("dice_weight", 0.5),
        ignore_index=loss_cfg.get("ignore_index", -1),
    )
