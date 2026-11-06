import math

import numpy as np
import pytest

from src.baselines import (
    despeckle,
    fit_global_threshold,
    otsu_from_vh,
    otsu_threshold,
    run_baselines,
    score_all_dry,
    score_otsu,
    score_provided_otsu,
    water_below,
)
from src.data.io import load_split
from src.results import load_results


def test_otsu_separates_a_bimodal_image():
    rng = np.random.default_rng(0)
    vh = rng.normal(-12, 1.0, size=(32, 32)).astype(np.float32)  # land
    vh[:10] = rng.normal(-24, 1.0, size=(10, 32))  # water: much lower backscatter
    vh[0, 0] = np.nan
    t = otsu_threshold(vh)
    assert -22 < t < -14  # anywhere in the gap between the two modes
    mask = otsu_from_vh(vh)
    assert mask.dtype == np.uint8
    # Gaussian tails can put a stray pixel on the wrong side, so allow ~1% error
    assert mask[1:10].mean() > 0.99 and mask[10:].mean() < 0.01
    assert mask[0, 0] == 0  # NaN predicted dry


def test_otsu_degenerate_inputs_predict_dry():
    assert otsu_from_vh(np.full((4, 4), np.nan)).sum() == 0
    assert otsu_from_vh(np.full((4, 4), -10.0)).sum() == 0


def test_all_dry_has_zero_iou(tier):
    scores = score_all_dry(load_split(tier, "train"))
    assert scores["iou"] == 0.0 and scores["recall"] == 0.0
    assert math.isnan(scores["precision"])
    assert scores["n_chips"] == 3


def test_otsu_scores_are_valid(tier):
    scores = score_otsu(load_split(tier, "train"))
    for k in ("iou", "f1", "precision", "recall", "acc"):
        assert 0.0 <= scores[k] <= 1.0


def test_provided_otsu_skipped_when_layer_missing(tier):
    assert score_provided_otsu(load_split(tier, "train")) is None


def test_global_threshold_is_fitted_on_given_chips(tier):
    train = load_split(tier, "train")
    t = fit_global_threshold(train)
    assert -30.0 <= t <= 5.0
    scores = score_otsu(load_split(tier, "test"), threshold=t)
    assert scores["threshold"] == t and 0.0 <= scores["iou"] <= 1.0


def test_water_below_threshold():
    vh = np.array([[-25.0, -10.0], [np.nan, -19.0]])
    assert water_below(vh, -18.0).tolist() == [[1, 0], [0, 1]]
    assert water_below(vh, None).sum() == 0


def test_despeckle_removes_isolated_pixels_and_keeps_nan():
    band = np.full((9, 9), -12.0, dtype=np.float32)
    band[4, 4] = -30.0  # one speckle "water" pixel in land
    band[0, 0] = np.nan
    out = despeckle(band, 3)
    assert out[4, 4] == -12.0
    assert np.isnan(out[0, 0]) and np.isfinite(out[1:, 1:]).all()
    assert despeckle(band, None) is band and despeckle(band, 1) is band


def test_despeckle_keeps_large_regions():
    band = np.full((20, 20), -12.0, dtype=np.float32)
    band[5:15, 5:15] = -25.0
    out = despeckle(band, 5)
    assert (out[7:13, 7:13] == -25.0).all() and out[0, 0] == -12.0


def test_run_baselines_writes_rows(tier, tmp_path):
    out = tmp_path / "results.csv"
    rows = run_baselines(tier, ["train", "test"], out, median_size=3)
    assert {r["exp"] for r in rows} == {
        "baseline_otsu_vh_global_med3", "baseline_otsu_vh_global", "baseline_otsu_vh_chip", "baseline_all_dry",
    }
    table = load_results(out)
    assert len(table) == 8
    run_baselines(tier, ["train", "test"], out, median_size=3)  # re-running replaces, not duplicates
    assert len(load_results(out)) == 8
    assert set(table["tier"]) == {tier.name}
