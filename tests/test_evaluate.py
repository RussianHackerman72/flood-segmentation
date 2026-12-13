"""Phase 6: per-chip / per-country evaluation, TTA, the paired bootstrap and error maps."""

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_tier, write_tif
from src.analysis import collect_per_chip, paired_bootstrap
from src.data.stats import compute_tier_stats, save_stats
from src.evaluate import (
    evaluate_run, flood_only_mask, per_chip_metrics, per_country_metrics, predict_dataset, summarize_counts,
)
from src.metrics import SegMetrics
from src.results import load_results
from src.train import run_dir_for, train
from src.utils.config import deep_merge, load_config
from src.utils.paths import BASE_CONFIG
from src.viz.plots import ERROR_COLORS, _hex_rgb, best_worst_chips, error_map


def random_preds(n=6, size=16, seed=0):
    rng = np.random.default_rng(seed)
    preds = {}
    for i in range(n):
        target = rng.integers(-1, 2, size=(size, size)).astype(np.int8)
        preds[f"{['Ghana', 'USA', 'India'][i % 3]}_{i}"] = {"prob": rng.uniform(0, 1, (size, size)).astype(np.float32),
                                                            "target": target}
    return preds


def test_per_chip_counts_sum_to_global_segmetrics():
    preds = random_preds()
    m = SegMetrics(from_logits=False)
    for p in preds.values():
        m.update(torch.from_numpy(p["prob"])[None], torch.from_numpy(p["target"].astype(np.int64))[None])
    expected = m.compute()

    chips = per_chip_metrics(preds)
    got = summarize_counts(chips)
    for k in ("tp", "fp", "fn", "tn", "n_valid"):
        assert got[k] == expected[k]
    assert got["iou"] == pytest.approx(expected["iou"])
    assert got["n_chips"] == len(preds)


def test_per_country_sums_counts_within_country():
    chips = per_chip_metrics(random_preds())
    countries = per_country_metrics(chips)
    assert set(countries["country"]) == {"Ghana", "USA", "India"}
    assert countries["n_chips"].sum() == len(chips)
    assert countries["tp"].sum() == chips["tp"].sum()
    ghana = chips[chips["country"] == "Ghana"]
    row = countries.set_index("country").loc["Ghana"]
    tp, fp, fn = ghana["tp"].sum(), ghana["fp"].sum(), ghana["fn"].sum()
    assert row["iou"] == pytest.approx(tp / (tp + fp + fn))


def test_per_chip_iou_is_nan_without_any_water():
    target = np.zeros((4, 4), dtype=np.int8)
    chips = per_chip_metrics({"Dry_1": {"prob": np.zeros((4, 4), np.float32), "target": target}})
    assert np.isnan(chips.loc[0, "iou"])
    assert chips.loc[0, "water_frac"] == 0.0


def test_flood_only_mask_ignores_permanent_water():
    target = np.array([[1, 1], [0, -1]], dtype=np.int8)
    jrc = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    out = flood_only_mask(target, jrc)
    np.testing.assert_array_equal(out, [[-1, 1], [-1, -1]])
    np.testing.assert_array_equal(target, [[1, 1], [0, -1]])  # input untouched


class _FirstChannel(torch.nn.Module):
    """'Model' whose logits are its first input channel: flip-equivariant, so TTA must change nothing."""

    def forward(self, x):
        return x[:, :1] * 3.0


class _TinyDS(torch.utils.data.Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randn(3, 2, 8, 8, generator=g)
        self.masks = torch.randint(0, 2, (3, 8, 8), generator=g)

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return {"image": self.images[i], "mask": self.masks[i], "chip_id": f"X_{i}"}


def test_tta_undoes_its_flips():
    ds = _TinyDS()
    plain = predict_dataset(_FirstChannel(), ds, torch.device("cpu"), batch_size=2)
    tta = predict_dataset(_FirstChannel(), ds, torch.device("cpu"), batch_size=2, tta=True)
    for cid in plain:
        np.testing.assert_allclose(tta[cid]["prob"], plain[cid]["prob"], atol=1e-6)
        expected = torch.sigmoid(ds.images[int(cid[-1]), 0] * 3.0).numpy()
        np.testing.assert_allclose(plain[cid]["prob"], expected, atol=1e-6)


def test_error_map_colors_each_class():
    target = np.array([[1, 1, 0, 0, -1]])
    pred = np.array([[1, 0, 1, 0, 1]])
    rgb = error_map(pred, target)
    for col, name in enumerate(["tp", "fn", "fp", "tn", "nodata"]):
        np.testing.assert_allclose(rgb[0, col], _hex_rgb(ERROR_COLORS[name]))


def test_best_worst_skips_nan_chips():
    df = pd.DataFrame({"chip_id": list("abcd"), "iou": [0.9, np.nan, 0.2, 0.5], "water_frac": [0.3, 0, 0.3, 0.001]})
    best, worst = best_worst_chips(df, k=1)
    assert best["chip_id"].tolist() == ["a"] and worst["chip_id"].tolist() == ["c"]
    best, _ = best_worst_chips(df, k=3, min_water_frac=0.01)
    assert set(best["chip_id"]) == {"a", "c"}


def _bootstrap_frame(counts_a, counts_b):
    rows = []
    for exp, counts in (("A", counts_a), ("B", counts_b)):
        for i, (tp, fp, fn) in enumerate(counts):
            rows.append({"exp": exp, "seed": 0, "model": "m", "inputs": "s1", "chip_id": f"c{i}", "country": "X",
                         "tp": tp, "fp": fp, "fn": fn, "tn": 100})
    return pd.DataFrame(rows)


def test_paired_bootstrap_identical_and_clearly_better():
    same = [(50, 10, 10), (30, 5, 20), (80, 2, 3), (10, 10, 10)]
    r = paired_bootstrap(_bootstrap_frame(same, same), "A", "B", n_boot=500)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0

    better = [(tp + 5, max(fp - 3, 0), max(fn - 3, 0)) for tp, fp, fn in same]
    r = paired_bootstrap(_bootstrap_frame(better, same), "A", "B", n_boot=500)
    assert r["diff"] > 0 and r["ci_low"] > 0 and r["p_a_better"] == 1.0


@pytest.fixture
def trained_run(tmp_path):
    tier = make_tier(tmp_path / "tier", {"train": ["Ghana_1", "USA_2"], "valid": ["Peru_3"], "test": ["Spain_4", "India_5"]},
                     size=64)
    for cid in ("Spain_4", "India_5"):
        jrc = np.zeros((1, 64, 64), dtype=np.uint8)
        jrc[0, :8] = 1  # a strip of "permanent water"
        write_tif(tier / "JRCWaterHand" / f"{cid}_JRCWaterHand.tif", jrc)
    stats = save_stats(compute_tier_stats(tier), tmp_path / "stats.json")
    overrides = {
        "name": "tiny",
        "data": {"root": str(tier), "stats": str(stats), "inputs": "s1", "crop_size": None},
        "loader": {"batch_size": 2, "num_workers": 0},
        "model": {"arch": "unet", "encoder": "resnet18", "pretrained": None},
        "train": {"epochs": 1},
        "logging": {"out_root": str(tmp_path / "outputs"), "backend": "none"},
    }
    cfg = deep_merge(load_config(BASE_CONFIG), overrides)
    train(cfg)
    return tmp_path, run_dir_for(cfg)


def test_evaluate_run_writes_per_chip_csv_that_sums_to_the_row(trained_run):
    tmp_path, run_dir = trained_run
    results = tmp_path / "results.csv"
    r = evaluate_run(run_dir, "test", results_path=results, device="cpu")
    chips = pd.read_csv(run_dir / "per_chip_test.csv")
    assert sorted(chips["chip_id"]) == ["India_5", "Spain_4"]
    assert int(chips["n_valid"].sum()) == r["n_valid"]
    tp, fp, fn = (chips[c].sum() for c in ("tp", "fp", "fn"))
    assert r["iou"] == pytest.approx(tp / (tp + fp + fn))
    assert "iou_flood" in r and {"tp_flood", "perm_water_frac"} <= set(chips.columns)
    # flood-only scoring ignores the JRC strip, so it sees fewer valid pixels
    assert (chips[["tp_flood", "fp_flood", "fn_flood", "tn_flood"]].sum(axis=1) < chips["n_valid"]).all()
    assert load_results(results).iloc[0]["iou"] == pytest.approx(r["iou"])

    r_tta = evaluate_run(run_dir, "test", results_path=results, tta=True, device="cpu")
    assert r_tta["exp"] == "tiny+tta" and (run_dir / "per_chip_test_tta.csv").exists()
    assert len(load_results(results)) == 2

    stacked = collect_per_chip(tmp_path / "outputs", "test")
    assert set(stacked["exp"]) == {"tiny"} and stacked["seed"].unique().tolist() == [42]
