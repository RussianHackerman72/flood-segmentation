"""End-to-end training on a tiny synthetic tier, on CPU, in a few seconds."""

import csv

import pytest
import torch

from conftest import make_tier
from src.checkpoint import load_checkpoint, save_checkpoint
from src.data.stats import compute_tier_stats, save_stats
from src.engine import EarlyStopping
from src.models.factory import build_model
from src.train import parse_overrides, run_dir_for, train
from src.utils.config import deep_merge, load_config
from src.utils.paths import BASE_CONFIG


@pytest.fixture
def cfg(tmp_path):
    tier = make_tier(tmp_path / "tier", {"train": ["Ghana_1", "USA_2", "India_3", "Spain_4"], "valid": ["Peru_5"]}, size=64)
    stats_path = save_stats(compute_tier_stats(tier), tmp_path / "stats.json")
    return deep_merge(load_config(BASE_CONFIG), {
        "name": "smoke",
        "data": {"root": str(tier), "stats": str(stats_path), "inputs": "s1", "crop_size": None},
        "loader": {"batch_size": 2, "num_workers": 0},
        "model": {"arch": "unet", "encoder": "resnet18", "pretrained": None},
        "train": {"epochs": 2, "lr": 1e-3},
        "logging": {"out_root": str(tmp_path / "outputs"), "backend": "none"},
    })


def _history(run_dir):
    with open(run_dir / "history.csv") as f:
        return list(csv.DictReader(f))


def test_full_run_writes_all_outputs(cfg):
    summary = train(cfg)
    run_dir = run_dir_for(cfg)
    for name in ("config.yaml", "history.csv", "last.pt", "best.pt", "summary.json", "done.flag"):
        assert (run_dir / name).exists(), name
    assert [int(r["epoch"]) for r in _history(run_dir)] == [1, 2]
    assert summary["last_epoch"] == 2


def test_existing_run_is_protected(cfg):
    train(cfg)
    with pytest.raises(FileExistsError):
        train(cfg)
    train(cfg, overwrite=True)  # explicit restart is allowed
    assert len(_history(run_dir_for(cfg))) == 2


def test_resume_continues_after_interruption(cfg):
    first = deep_merge(cfg, {"train": {"epochs": 1}})
    train(first)
    run_dir = run_dir_for(cfg)
    (run_dir / "done.flag").unlink()  # pretend the session died after epoch 1

    train(deep_merge(cfg, {"train": {"epochs": 3}}), resume=True)
    assert [int(r["epoch"]) for r in _history(run_dir)] == [1, 2, 3]
    state = torch.load(run_dir / "last.pt", weights_only=True)
    assert state["epoch"] == 3 and state["optimizer"] is not None


def test_checkpoint_round_trip_restores_weights(cfg, tmp_path):
    model = build_model(cfg)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(tmp_path / "ck.pt", model, optimizer, epoch=7, best_metric=0.5, cfg=cfg)
    fresh = build_model(cfg)
    state = load_checkpoint(tmp_path / "ck.pt", fresh, torch.optim.AdamW(fresh.parameters()))
    assert state["epoch"] == 7 and state["best_metric"] == 0.5
    for a, b in zip(model.state_dict().values(), fresh.state_dict().values()):
        assert torch.equal(a, b)


def test_early_stopping():
    stopper = EarlyStopping(patience=2)
    assert not stopper.step(0.5)
    assert not stopper.step(float("nan"))  # NaN is not an improvement
    assert stopper.step(0.4)  # second bad epoch -> stop
    assert stopper.best == 0.5


def test_parse_overrides():
    assert parse_overrides(["train.lr=1e-3", "data.root=data/work", "data.subset=null"]) == {
        "train": {"lr": 1e-3}, "data": {"root": "data/work", "subset": None},
    }
    with pytest.raises(ValueError):
        parse_overrides(["oops"])
