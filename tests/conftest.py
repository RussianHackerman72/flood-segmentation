"""Synthetic Sen1Floods11-style tiers for fast, offline tests."""

import csv

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

SIZE = 8


def write_tif(path, arr, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    count, h, w = arr.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=count, dtype=arr.dtype,
        crs="EPSG:4326", transform=from_origin(0, 0, 0.0001, 0.0001), nodata=nodata,
    ) as dst:
        dst.write(arr)


def make_tier(root, splits: dict[str, list[str]], with_s2: bool = True, seed: int = 0, size: int = SIZE):
    """Write a tiny tier in the exact layout fetch_subset.py produces."""
    SIZE = size  # noqa: N806 (shadows the module default for this call)
    rng = np.random.default_rng(seed)
    (root / "splits").mkdir(parents=True, exist_ok=True)
    for split, chip_ids in splits.items():
        with open(root / "splits" / f"flood_{split}_data.csv", "w", newline="") as f:
            writer = csv.writer(f)
            for cid in chip_ids:
                writer.writerow([f"{cid}_S1Hand.tif", f"{cid}_LabelHand.tif"])
        for cid in chip_ids:
            s1 = rng.uniform(-35, 8, size=(2, SIZE, SIZE)).astype(np.float32)
            s1[:, 0, 0] = np.nan  # S1 NoData
            write_tif(root / "S1Hand" / f"{cid}_S1Hand.tif", s1, nodata=np.nan)

            label = rng.integers(0, 2, size=(1, SIZE, SIZE)).astype(np.int16)
            label[0, 0, 0] = -1
            write_tif(root / "LabelHand" / f"{cid}_LabelHand.tif", label)

            if with_s2:
                s2 = rng.integers(1, 5000, size=(13, SIZE, SIZE)).astype(np.int16)
                s2[:, -1, -1] = 0  # S2 NoData
                write_tif(root / "S2Hand" / f"{cid}_S2Hand.tif", s2, nodata=0)
    return root


@pytest.fixture
def tier(tmp_path):
    return make_tier(
        tmp_path / "tier",
        {"train": ["Ghana_1", "Sri-Lanka_2", "USA_3"], "valid": ["India_4"], "test": ["Spain_5"]},
    )


@pytest.fixture
def tier_no_s2(tmp_path):
    return make_tier(tmp_path / "tier_no_s2", {"train": ["Ghana_1", "USA_3"]}, with_s2=False)
