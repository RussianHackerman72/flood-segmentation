import pytest
import torch

from src.data.dataset import Sen1Floods11Dataset, in_channels
from src.data.loaders import build_dataloaders
from src.data.stats import compute_tier_stats, save_stats
from src.data.transforms import build_train_transforms

BANDS = ["B2", "B3", "B4", "B8"]


@pytest.fixture
def stats(tier):
    return compute_tier_stats(tier)


@pytest.mark.parametrize("inputs, channels", [("s1", 2), ("s2", 4), ("s1s2", 6)])
def test_item_shapes_and_values(tier, stats, inputs, channels):
    ds = Sen1Floods11Dataset(tier, "train", inputs=inputs, s2_bands=BANDS, stats=stats)
    assert len(ds) == 3 and ds.num_channels == channels
    item = ds[0]
    assert item["image"].shape == (channels, 8, 8)
    assert item["image"].dtype == torch.float32
    assert torch.isfinite(item["image"]).all()
    assert item["mask"].shape == (8, 8) and item["mask"].dtype == torch.int64
    assert set(item["mask"].unique().tolist()) <= {-1, 0, 1}
    assert item["chip_id"] == "Ghana_1"


def test_in_channels():
    assert in_channels("s1", BANDS) == 2
    assert in_channels("s2", ["B2", "B3"]) == 2
    assert in_channels("s1s2", BANDS) == 6
    with pytest.raises(ValueError):
        in_channels("rgb", BANDS)


def test_subset_limits_length(tier, stats):
    assert len(Sen1Floods11Dataset(tier, "train", stats=stats, subset=2)) == 2


def test_stats_can_be_a_path(tier, stats, tmp_path):
    path = save_stats(stats, tmp_path / "stats.json")
    assert Sen1Floods11Dataset(tier, "train", stats=path)[0]["image"].shape[0] == 2


def test_s2_modes_fail_clearly_without_s2(tier_no_s2):
    stats = compute_tier_stats(tier_no_s2)
    Sen1Floods11Dataset(tier_no_s2, "train", inputs="s1", stats=stats)  # s1 is fine
    with pytest.raises(ValueError, match="no-s2"):
        Sen1Floods11Dataset(tier_no_s2, "train", inputs="s1s2", stats=stats)


def test_missing_stats_or_bad_inputs_rejected(tier, stats):
    with pytest.raises(ValueError):
        Sen1Floods11Dataset(tier, "train", stats=None)
    with pytest.raises(ValueError):
        Sen1Floods11Dataset(tier, "train", inputs="rgb", stats=stats)


def test_train_transform_crops(tier, stats):
    cfg = {"seed": 0, "data": {"crop_size": 4}}
    ds = Sen1Floods11Dataset(tier, "train", inputs="s1s2", s2_bands=BANDS, stats=stats, transform=build_train_transforms(cfg))
    item = ds[0]
    assert item["image"].shape == (6, 4, 4) and item["mask"].shape == (4, 4)


def test_dataloaders_from_config(tier, stats, tmp_path):
    stats_path = save_stats(stats, tmp_path / "stats.json")
    cfg = {
        "seed": 0,
        "data": {"root": str(tier), "inputs": "s1s2", "s2_bands": BANDS, "stats": str(stats_path),
                 "sar_clip": [-30.0, 5.0], "s2_clip": None, "crop_size": 4, "subset": None},
        "loader": {"batch_size": 2, "num_workers": 0},
    }
    train, valid, test = build_dataloaders(cfg)
    batch = next(iter(train))
    assert batch["image"].shape == (2, 6, 4, 4)
    assert batch["mask"].shape == (2, 4, 4)
    assert len(batch["chip_id"]) == 2
    assert next(iter(valid))["image"].shape == (1, 6, 8, 8)  # eval keeps full chips
    assert len(test.dataset) == 1
