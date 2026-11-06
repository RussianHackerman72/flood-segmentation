"""Metric checks against small examples computed by hand."""

import math

import numpy as np
import pytest
import torch

from src.metrics import SegMetrics, confusion_counts, metrics_from_counts, to_binary

# 3x3 example (-1 = NoData in the target)
#   target          pred
#   1  1  0         1  0  0
#   0 -1  1         1  1  1
#   0  0 -1         0  0  1
TARGET = np.array([[1, 1, 0], [0, -1, 1], [0, 0, -1]])
PRED = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 1]])
# valid pixels: 7. TP: (0,0),(1,2) = 2. FN: (0,1) = 1. FP: (1,0) = 1. TN: (0,2),(2,0),(2,1) = 3.
# The two predictions on NoData pixels (1,1) and (2,2) must not count.


def test_hand_computed_counts_and_metrics():
    tp, fp, fn, tn = confusion_counts(PRED, TARGET)
    assert (tp, fp, fn, tn) == (2, 1, 1, 3)
    m = metrics_from_counts(tp, fp, fn, tn)
    assert m["iou"] == pytest.approx(2 / 4)
    assert m["f1"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["acc"] == pytest.approx(5 / 7)
    assert m["n_valid"] == 7


def test_all_nodata_counts_nothing():
    target = np.full((3, 3), -1)
    assert confusion_counts(np.ones((3, 3)), target) == (0, 0, 0, 0)
    m = metrics_from_counts(0, 0, 0, 0)
    assert all(math.isnan(m[k]) for k in ("iou", "f1", "precision", "recall", "acc"))


def test_no_water_anywhere_gives_nan_iou_but_perfect_accuracy():
    target = np.zeros((3, 3))
    m = metrics_from_counts(*confusion_counts(np.zeros((3, 3)), target))
    assert math.isnan(m["iou"]) and math.isnan(m["precision"]) and math.isnan(m["recall"])
    assert m["acc"] == 1.0


def test_all_dry_prediction_shows_accuracy_is_misleading():
    target = np.zeros((10, 10))
    target[0, :] = 1  # 10% water
    m = metrics_from_counts(*confusion_counts(np.zeros((10, 10)), target))
    assert m["acc"] == pytest.approx(0.9)
    assert m["iou"] == 0.0 and m["recall"] == 0.0
    assert math.isnan(m["precision"])  # nothing predicted as water


def test_perfect_prediction():
    target = np.array([[1, 0], [-1, 1]])
    m = metrics_from_counts(*confusion_counts(np.array([[1, 0], [0, 1]]), target))
    assert m["iou"] == 1.0 and m["f1"] == 1.0


def test_shape_mismatch_rejected():
    with pytest.raises(ValueError):
        confusion_counts(np.zeros((2, 2)), np.zeros((3, 3)))


def test_to_binary_handles_logits_probs_and_hard_preds():
    logits = torch.tensor([[[[-2.0, 0.5], [3.0, -0.1]]]])  # [1, 1, 2, 2]
    assert to_binary(logits).tolist() == [[[0, 1], [1, 0]]]
    probs = torch.tensor([[0.2, 0.7]])
    assert to_binary(probs, from_logits=False).tolist() == [[0, 1]]
    assert to_binary(torch.tensor([[0, 1]])).tolist() == [[0, 1]]
    assert to_binary(np.array([[-1.0, 1.0]])).tolist() == [[0, 1]]


def test_segmetrics_accumulates_over_batches_like_one_big_batch():
    rng = np.random.default_rng(0)
    target = rng.integers(-1, 2, size=(6, 8, 8))
    logits = torch.from_numpy(rng.normal(size=(6, 1, 8, 8)).astype(np.float32))
    target_t = torch.from_numpy(target)

    split = SegMetrics()
    split.update(logits[:2], target_t[:2])
    split.update(logits[2:], target_t[2:])
    whole = SegMetrics()
    whole.update(logits, target_t)
    assert split.compute() == whole.compute()


def test_segmetrics_matches_hand_example_and_resets():
    m = SegMetrics()
    counts = m.update(torch.from_numpy(PRED)[None], torch.from_numpy(TARGET)[None])
    assert counts == (2, 1, 1, 3)
    assert m.compute()["iou"] == pytest.approx(0.5)
    m.reset()
    assert m.compute()["n_valid"] == 0
