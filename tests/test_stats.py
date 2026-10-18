import numpy as np
import pytest

from src.data.io import load_split, read_tif
from src.data.stats import compute_channel_stats, compute_tier_stats, load_stats, save_stats


def _expected(records, modality, clip=None, nodata=None):
    values = []
    for rec in records:
        arr, _ = read_tif(rec.s1 if modality == "s1" else rec.s2)
        values.append(arr.reshape(arr.shape[0], -1))
    stacked = np.concatenate(values, axis=1).astype(np.float64)
    means, stds = [], []
    for ch in stacked:
        ch = ch[np.isfinite(ch)]
        if nodata is not None:
            ch = ch[ch != nodata]
        if clip is not None:
            ch = np.clip(ch, *clip)
        means.append(ch.mean())
        stds.append(ch.std())
    return np.array(means), np.array(stds)


def test_s1_stats_match_numpy_and_ignore_nan(tier):
    records = load_split(tier, "train")
    stats = compute_channel_stats(records, "s1", clip=(-30.0, 5.0))
    mean, std = _expected(records, "s1", clip=(-30.0, 5.0))
    np.testing.assert_allclose(stats["mean"], mean, rtol=1e-6)
    np.testing.assert_allclose(stats["std"], std, rtol=1e-6)
    assert stats["bands"] == ["VV", "VH"]
    assert stats["min"][0] >= -30.0 and stats["max"][0] <= 5.0
    assert all(f > 0 for f in stats["invalid_frac"])  # the NaN pixel was counted as invalid


def test_s2_stats_skip_zero_nodata(tier):
    records = load_split(tier, "train")
    stats = compute_channel_stats(records, "s2")
    mean, _ = _expected(records, "s2", nodata=0)
    np.testing.assert_allclose(stats["mean"], mean, rtol=1e-6)
    assert len(stats["bands"]) == 13
    assert min(stats["min"]) > 0


def test_tier_stats_use_train_split_only(tier):
    stats = compute_tier_stats(tier)
    assert stats["split"] == "train"
    assert stats["s1"]["n_chips"] == 3 and stats["s2"]["n_chips"] == 3


def test_tier_without_s2_has_only_s1(tier_no_s2):
    stats = compute_tier_stats(tier_no_s2)
    assert "s2" not in stats
    with pytest.raises(ValueError):
        compute_channel_stats(load_split(tier_no_s2, "train"), "s2")


def test_save_load_round_trip(tier, tmp_path):
    stats = compute_tier_stats(tier)
    path = save_stats(stats, tmp_path / "processed" / "stats.json")
    assert load_stats(path) == stats
