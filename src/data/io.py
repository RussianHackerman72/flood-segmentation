"""Reading a Sen1Floods11 data tier as written by scripts/fetch_subset.py.

Tier layout:
    <root>/S1Hand/<chip>_S1Hand.tif            2 bands: VV, VH (dB)
    <root>/S2Hand/<chip>_S2Hand.tif            13 bands: S2_BANDS
    <root>/LabelHand/<chip>_LabelHand.tif      -1 NoData, 0 not water, 1 water
    <root>/JRCWaterHand/, S1OtsuLabelHand/     optional extra layers
    <root>/splits/flood_<split>_data.csv       rows: <chip>_S1Hand.tif,<chip>_LabelHand.tif
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

S1_BANDS = ["VV", "VH"]
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}


@dataclass(frozen=True)
class ChipRecord:
    chip_id: str
    country: str
    s1: Path
    label: Path
    s2: Path | None = None
    jrc: Path | None = None
    otsu: Path | None = None

    @property
    def has_s2(self) -> bool:
        return self.s2 is not None


def read_tif(path: str | Path, dtype: str | None = "float32") -> tuple[np.ndarray, dict]:
    """Read a GeoTIFF as a [C, H, W] array plus its rasterio profile (CRS, transform, ...)."""
    with rasterio.open(path) as src:
        arr = src.read()
        profile = src.profile.copy()
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr, profile


def read_label(path: str | Path) -> np.ndarray:
    """Read a label/mask layer as int16 [H, W] with values in {-1, 0, 1}."""
    arr, _ = read_tif(path, dtype=None)
    return arr[0].astype(np.int16)


def chip_id_from_filename(name: str) -> str:
    """'Ghana_103272_S1Hand.tif' -> 'Ghana_103272' (same rule as fetch_subset.py)."""
    name = Path(name).name
    if "_S1Hand" not in name:
        raise ValueError(f"not an S1Hand filename: {name!r}")
    return name.split("_S1Hand")[0]


def country_from_chip_id(chip_id: str) -> str:
    """'Ghana_103272' -> 'Ghana', 'Sri-Lanka_249079' -> 'Sri-Lanka'."""
    return chip_id.split("_")[0]


def _optional(path: Path) -> Path | None:
    return path if path.exists() else None


def load_split(data_root: str | Path, split: str) -> list[ChipRecord]:
    """Parse a tier's split CSV into ChipRecords. S1 and label files must exist."""
    if split not in SPLIT_FILES:
        raise ValueError(f"split must be one of {list(SPLIT_FILES)}, got {split!r}")
    root = Path(data_root)
    csv_path = root / "splits" / SPLIT_FILES[split]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Fetch the tier first, e.g.: python scripts/fetch_subset.py --out {root}"
        )

    records, missing = [], []
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if not row or "_S1Hand" not in row[0]:
                continue
            cid = chip_id_from_filename(row[0].strip())
            s1 = root / "S1Hand" / f"{cid}_S1Hand.tif"
            label = root / "LabelHand" / f"{cid}_LabelHand.tif"
            missing += [p for p in (s1, label) if not p.exists()]
            records.append(
                ChipRecord(
                    chip_id=cid,
                    country=country_from_chip_id(cid),
                    s1=s1,
                    label=label,
                    s2=_optional(root / "S2Hand" / f"{cid}_S2Hand.tif"),
                    jrc=_optional(root / "JRCWaterHand" / f"{cid}_JRCWaterHand.tif"),
                    otsu=_optional(root / "S1OtsuLabelHand" / f"{cid}_S1OtsuLabelHand.tif"),
                )
            )

    if missing:
        listed = "\n  ".join(str(p) for p in missing[:5])
        raise FileNotFoundError(f"{len(missing)} file(s) listed in {csv_path.name} are missing, e.g.:\n  {listed}")
    return records
