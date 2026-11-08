"""Evaluation, aggregation and the grid runner on a tiny synthetic tier."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import make_tier
from src.data.stats import compute_tier_stats, save_stats
from src.evaluate import evaluate_run
from src.results import aggregate, append_result, has_result, load_results
from src.train import run_dir_for, train
from src.utils.config import deep_merge, load_config
from src.utils.paths import BASE_CONFIG

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(tmp_path):
    tier = make_tier(tmp_path / "tier", {"train": ["Ghana_1", "USA_2"], "valid": ["Peru_3"], "test": ["Spain_4", "India_5"]},
                     size=64)
    stats = save_stats(compute_tier_stats(tier), tmp_path / "stats.json")
    overrides = {
        "name": "tiny",
        "data": {"root": str(tier), "stats": str(stats), "inputs": "s1", "crop_size": None},
        "loader": {"batch_size": 2, "num_workers": 0},
        "model": {"arch": "unet", "encoder": "resnet18", "pretrained": None},
        "train": {"epochs": 1},
        "logging": {"out_root": str(tmp_path / "outputs"), "backend": "none"},
    }
    return tmp_path, overrides


def test_evaluate_run_records_a_row(setup):
    tmp_path, overrides = setup
    cfg = deep_merge(load_config(BASE_CONFIG), overrides)
    train(cfg)
    results = tmp_path / "results.csv"
    r = evaluate_run(run_dir_for(cfg), "test", results_path=results)
    assert r["n_chips"] == 2 and r["model"] == "unet/resnet18" and r["labels"] == "hand"
    assert 0.0 <= r["iou"] <= 1.0
    assert has_result("tiny", 42, "tier", "test", results)
    assert not has_result("tiny", 42, "tier", "valid", results)


def test_aggregate_mean_and_std(tmp_path):
    path = tmp_path / "r.csv"
    for seed, iou in [(0, 0.5), (1, 0.7), (2, 0.6)]:
        append_result({"exp": "e1", "model": "unet", "inputs": "s1", "seed": seed, "tier": "work",
                       "split": "test", "iou": iou, "f1": iou, "precision": iou, "recall": iou}, path)
    agg = aggregate(path)
    row = agg.iloc[0]
    assert row["n_seeds"] == 3
    assert row["iou_mean"] == pytest.approx(0.6)
    assert row["iou_std"] == pytest.approx(0.1)


def test_tbd_inputs_fail_fast(setup):
    _, overrides = setup
    cfg = deep_merge(load_config(BASE_CONFIG), deep_merge(overrides, {"data": {"inputs": "TBD"}}))
    with pytest.raises(ValueError, match="inputs"):
        train(cfg)


def test_run_grid_trains_evaluates_then_skips(setup):
    tmp_path, overrides = setup
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(overrides))
    results = tmp_path / "outputs" / "results.csv"  # results path follows FLOOD_OUTPUT_ROOT
    env = {**__import__("os").environ, "FLOOD_OUTPUT_ROOT": str(tmp_path / "outputs")}
    cmd = [sys.executable, str(REPO / "scripts" / "run_grid.py"), "--configs", str(cfg_path), "--seeds", "0", "1"]

    first = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert first.returncode == 0, first.stderr[-2000:]
    assert "training new" in first.stdout
    table = load_results(results)
    assert len(table) == 4  # 2 seeds x (valid, test)
    run_dir = tmp_path / "outputs" / "tiny_s0"
    assert (run_dir / "best.pt").exists() and not (run_dir / "last.pt").exists()  # pruned after finishing

    second = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)
    assert second.returncode == 0, second.stderr[-2000:]
    assert second.stdout.count("training done, evaluation missing for none") == 2
