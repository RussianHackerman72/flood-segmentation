"""PyTorch Dataset for a Sen1Floods11 tier, serving S1, S2 or early-fused S1+S2 inputs."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.io import load_split, read_label, read_tif
from src.data.preprocess import preprocess_s1, preprocess_s2
from src.data.stats import load_stats

INPUT_MODES = ("s1", "s2", "s1s2")


def in_channels(inputs: str, s2_bands: list[str]) -> int:
    """Number of model input channels for an input mode."""
    if inputs not in INPUT_MODES:
        raise ValueError(f"inputs must be one of {INPUT_MODES}, got {inputs!r}")
    return {"s1": 2, "s2": len(s2_bands), "s1s2": 2 + len(s2_bands)}[inputs]


class Sen1Floods11Dataset(Dataset):
    """Each item: {"image": float32 [C, H, W], "mask": int64 [H, W] in {-1, 0, 1}, "chip_id": str}.

    -1 (NoData) is kept in the mask so the loss and metrics can ignore it.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        inputs: str = "s1",
        s2_bands: list[str] | None = None,
        stats: dict | str | Path | None = None,
        transform=None,
        subset: int | None = None,
        sar_clip: tuple[float, float] | None = (-30.0, 5.0),
        s2_clip: tuple[float, float] | None = None,
    ):
        if inputs not in INPUT_MODES:
            raise ValueError(f"inputs must be one of {INPUT_MODES}, got {inputs!r}")
        if stats is None:
            raise ValueError("normalization stats are required (dict or path to norm_stats_<tier>.json)")

        self.inputs = inputs
        self.s2_bands = list(s2_bands or ["B2", "B3", "B4", "B8"])
        self.stats = load_stats(stats) if isinstance(stats, (str, Path)) else stats
        self.transform = transform
        self.sar_clip = tuple(sar_clip) if sar_clip is not None else None
        self.s2_clip = tuple(s2_clip) if s2_clip is not None else None

        records = load_split(root, split)
        if subset is not None:
            records = records[:subset]
        if inputs != "s1":
            no_s2 = [r.chip_id for r in records if not r.has_s2]
            if no_s2:
                raise ValueError(
                    f"inputs={inputs!r} needs S2, but {len(no_s2)} chip(s) in {split} have none "
                    f"(e.g. {no_s2[0]}); this tier was probably fetched with --no-s2"
                )
        self.records = records

    @property
    def num_channels(self) -> int:
        return in_channels(self.inputs, self.s2_bands)

    def __len__(self) -> int:
        return len(self.records)

    def load_image(self, idx: int) -> np.ndarray:
        """Preprocessed [C, H, W] float32 image for a record, before augmentation."""
        rec = self.records[idx]
        parts = []
        if self.inputs in ("s1", "s1s2"):
            s1, _ = read_tif(rec.s1)
            parts.append(preprocess_s1(s1, self.stats, self.sar_clip))
        if self.inputs in ("s2", "s1s2"):
            s2, _ = read_tif(rec.s2)
            parts.append(preprocess_s2(s2, self.stats, self.s2_bands, self.s2_clip))
        return np.concatenate(parts, axis=0)

    def __getitem__(self, idx: int) -> dict:
        image = self.load_image(idx)
        mask = read_label(self.records[idx].label)

        if self.transform is not None:
            out = self.transform(image=np.moveaxis(image, 0, -1), mask=mask)
            image = np.moveaxis(out["image"], -1, 0)
            mask = out["mask"]

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64)),
            "chip_id": self.records[idx].chip_id,
        }
