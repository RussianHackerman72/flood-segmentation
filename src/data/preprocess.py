"""Cleaning and normalization applied to every chip before it reaches a model.

Order for each modality: mark invalid pixels -> clip -> normalize with the
train-split stats -> set invalid pixels to 0 (= the channel mean after
normalization). The same functions are reused for inference in Phase 7.
"""

import numpy as np

from src.data.io import S1_BANDS, S2_BANDS


def select_s2_bands(x: np.ndarray, bands: list[str]) -> np.ndarray:
    """Pick named bands from a 13-band S2 array [13, H, W] -> [len(bands), H, W]."""
    if x.shape[0] != len(S2_BANDS):
        raise ValueError(f"expected {len(S2_BANDS)} S2 bands, got {x.shape[0]}")
    unknown = [b for b in bands if b not in S2_BANDS]
    if unknown:
        raise ValueError(f"unknown S2 band(s) {unknown}; valid: {S2_BANDS}")
    return x[[S2_BANDS.index(b) for b in bands]]


def clean_sar(x: np.ndarray, clip: tuple[float, float] | None = (-30.0, 5.0)) -> tuple[np.ndarray, np.ndarray]:
    """S1 in dB: NaN/inf are invalid. Returns (cleaned float32 array, invalid mask [C, H, W])."""
    x = x.astype(np.float32, copy=True)
    invalid = ~np.isfinite(x)
    fill = clip[0] if clip is not None else 0.0
    x[invalid] = fill
    if clip is not None:
        np.clip(x, clip[0], clip[1], out=x)
    return x, invalid


def clean_optical(
    x: np.ndarray, nodata: float = 0.0, clip: tuple[float, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """S2 reflectance: NaN/inf and `nodata` (0) are invalid. Returns (cleaned float32 array, invalid mask)."""
    x = x.astype(np.float32, copy=True)
    invalid = ~np.isfinite(x) | (x == nodata)
    x[invalid] = 0.0
    if clip is not None:
        np.clip(x, clip[0], clip[1], out=x)
    return x, invalid


def normalize(x: np.ndarray, mean, std, eps: float = 1e-6) -> np.ndarray:
    """Per-channel (x - mean) / std for a [C, H, W] array."""
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
    std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)
    if mean.shape[0] != x.shape[0] or std.shape[0] != x.shape[0]:
        raise ValueError(f"stats have {mean.shape[0]} channels but the array has {x.shape[0]}")
    return (x - mean) / (std + eps)


def _band_stats(modality_stats: dict, bands: list[str]) -> tuple[list[float], list[float]]:
    idx = [modality_stats["bands"].index(b) for b in bands]
    return [modality_stats["mean"][i] for i in idx], [modality_stats["std"][i] for i in idx]


def preprocess_s1(x: np.ndarray, stats: dict, clip: tuple[float, float] | None = (-30.0, 5.0)) -> np.ndarray:
    """Raw S1Hand [2, H, W] -> normalized float32, invalid pixels set to 0."""
    x, invalid = clean_sar(x, clip)
    mean, std = _band_stats(stats["s1"], S1_BANDS)
    x = normalize(x, mean, std)
    x[invalid] = 0.0
    return x


def preprocess_s2(
    x: np.ndarray, stats: dict, bands: list[str], clip: tuple[float, float] | None = None
) -> np.ndarray:
    """Raw S2Hand [13, H, W] -> selected bands, normalized float32, invalid pixels set to 0."""
    if "s2" not in stats:
        raise KeyError("stats have no 's2' entry; recompute them on a tier that includes S2")
    x, invalid = clean_optical(select_s2_bands(x, bands), clip=clip)
    mean, std = _band_stats(stats["s2"], bands)
    x = normalize(x, mean, std)
    x[invalid] = 0.0
    return x
