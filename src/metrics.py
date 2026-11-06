"""Segmentation metrics for the water class, with NoData pixels ignored.

Counts (TP, FP, FN, TN) are summed over the whole dataset and the metrics are
computed once from the totals, never averaged per batch or per chip. A metric
whose denominator is zero (e.g. IoU when neither prediction nor target contains
water) is NaN rather than a made-up 0 or 1.
"""

import math

import numpy as np
import torch


def _to_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def confusion_counts(pred, target, ignore_index: int = -1) -> tuple[int, int, int, int]:
    """(TP, FP, FN, TN) for the water class over pixels where target != ignore_index.

    `pred` is a hard 0/1 prediction with the same shape as `target`.
    """
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")
    valid = target != ignore_index
    p = pred[valid].astype(bool)
    t = target[valid] == 1
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(np.count_nonzero(~p & ~t))
    return tp, fp, fn, tn


def _ratio(num: int, den: int) -> float:
    return num / den if den > 0 else math.nan


def iou(tp: int, fp: int, fn: int) -> float:
    return _ratio(tp, tp + fp + fn)


def f1(tp: int, fp: int, fn: int) -> float:
    return _ratio(2 * tp, 2 * tp + fp + fn)


def precision(tp: int, fp: int) -> float:
    return _ratio(tp, tp + fp)


def recall(tp: int, fn: int) -> float:
    return _ratio(tp, tp + fn)


def accuracy(tp: int, fp: int, fn: int, tn: int) -> float:
    """Reported only to show why it is misleading under class imbalance."""
    return _ratio(tp + tn, tp + fp + fn + tn)


def metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict:
    return {
        "iou": iou(tp, fp, fn),
        "f1": f1(tp, fp, fn),
        "precision": precision(tp, fp),
        "recall": recall(tp, fn),
        "acc": accuracy(tp, fp, fn, tn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_valid": tp + fp + fn + tn,
    }


def to_binary(output, threshold: float = 0.5, from_logits: bool = True):
    """Model output -> hard 0/1 prediction.

    Floating inputs are logits (or probabilities if from_logits=False) and are
    thresholded; integer/bool inputs are taken as already-hard predictions.
    A [B, 1, H, W] output is squeezed to [B, H, W].
    """
    if isinstance(output, torch.Tensor):
        if output.ndim == 4 and output.shape[1] == 1:
            output = output[:, 0]
        if output.is_floating_point():
            probs = torch.sigmoid(output) if from_logits else output
            return (probs > threshold).to(torch.uint8)
        return output.to(torch.uint8)
    output = np.asarray(output)
    if output.ndim == 4 and output.shape[1] == 1:
        output = output[:, 0]
    if np.issubdtype(output.dtype, np.floating):
        probs = 1.0 / (1.0 + np.exp(-output)) if from_logits else output
        return (probs > threshold).astype(np.uint8)
    return output.astype(np.uint8)


class SegMetrics:
    """Accumulates confusion counts across batches; compute() gives dataset-level metrics."""

    def __init__(self, threshold: float = 0.5, from_logits: bool = True, ignore_index: int = -1):
        self.threshold = threshold
        self.from_logits = from_logits
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, output, target) -> tuple[int, int, int, int]:
        """Add one batch. Returns that batch's counts (handy for per-chip breakdowns)."""
        pred = to_binary(output, self.threshold, self.from_logits)
        counts = confusion_counts(pred, target, self.ignore_index)
        self.tp += counts[0]
        self.fp += counts[1]
        self.fn += counts[2]
        self.tn += counts[3]
        return counts

    def compute(self) -> dict:
        return metrics_from_counts(self.tp, self.fp, self.fn, self.tn)
