"""Per-channel normalization statistics, computed from the TRAINING split only.

    python -m src.data.stats --root data/dev --out data/processed/norm_stats_dev.json

Values that are NaN/inf (S1 NoData) or equal to the layer's nodata value (S2 uses 0)
are excluded. S1 values are clipped to --sar-clip before the statistics are taken,
matching the preprocessing applied at training time.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.data.io import S1_BANDS, S2_BANDS, ChipRecord, load_split, read_tif

MODALITIES = {
    "s1": {"bands": S1_BANDS, "nodata": None},
    "s2": {"bands": S2_BANDS, "nodata": 0.0},
}


def _valid_values(channel: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(channel)
    if nodata is not None:
        valid &= channel != nodata
    return channel[valid]


def compute_channel_stats(
    records: list[ChipRecord],
    modality: str,
    clip: tuple[float, float] | None = None,
    sample_per_chip: int = 20_000,
    seed: int = 0,
) -> dict:
    """Streaming per-channel mean/std over all valid pixels, plus 1st/99th percentiles.

    Mean and std are exact (float64 running sums). Percentiles come from a random
    sample of `sample_per_chip` valid pixels per chip and channel, so memory stays
    small for larger tiers.
    """
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {list(MODALITIES)}, got {modality!r}")
    spec = MODALITIES[modality]
    n_bands = len(spec["bands"])
    rng = np.random.default_rng(seed)

    count = np.zeros(n_bands, dtype=np.float64)
    total = np.zeros(n_bands, dtype=np.float64)
    total_sq = np.zeros(n_bands, dtype=np.float64)
    vmin = np.full(n_bands, np.inf)
    vmax = np.full(n_bands, -np.inf)
    invalid = np.zeros(n_bands, dtype=np.float64)
    pixels = 0
    samples: list[list[np.ndarray]] = [[] for _ in range(n_bands)]

    used = 0
    for rec in records:
        path = rec.s1 if modality == "s1" else rec.s2
        if path is None:
            continue
        arr, _ = read_tif(path)
        if arr.shape[0] != n_bands:
            raise ValueError(f"{path.name}: expected {n_bands} bands for {modality}, got {arr.shape[0]}")
        used += 1
        pixels += arr[0].size

        for c in range(n_bands):
            vals = _valid_values(arr[c], spec["nodata"]).astype(np.float64)
            invalid[c] += arr[c].size - vals.size
            if clip is not None:
                vals = np.clip(vals, clip[0], clip[1])
            if vals.size == 0:
                continue
            count[c] += vals.size
            total[c] += vals.sum()
            total_sq[c] += np.square(vals).sum()
            vmin[c] = min(vmin[c], vals.min())
            vmax[c] = max(vmax[c], vals.max())
            k = min(sample_per_chip, vals.size)
            samples[c].append(rng.choice(vals, size=k, replace=False))

    if used == 0:
        raise ValueError(f"no {modality} files found in the given records")
    if np.any(count == 0):
        raise ValueError(f"some {modality} channels have no valid pixels")

    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - np.square(mean), 0.0))
    p01, p99 = [], []
    for c in range(n_bands):
        s = np.concatenate(samples[c])
        p01.append(float(np.percentile(s, 1)))
        p99.append(float(np.percentile(s, 99)))

    return {
        "bands": list(spec["bands"]),
        "n_chips": used,
        "clip": list(clip) if clip is not None else None,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "min": vmin.tolist(),
        "max": vmax.tolist(),
        "p01": p01,
        "p99": p99,
        "invalid_frac": (invalid / pixels).tolist(),
    }


def compute_tier_stats(data_root: str | Path, sar_clip: tuple[float, float] | None = (-30.0, 5.0)) -> dict:
    """Stats for every available modality of a tier, from its train split."""
    records = load_split(data_root, "train")
    stats = {"root": str(data_root), "split": "train", "s1": compute_channel_stats(records, "s1", clip=sar_clip)}
    if any(r.has_s2 for r in records):
        stats["s2"] = compute_channel_stats(records, "s2")
    return stats


def save_stats(stats: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2))
    return path


def load_stats(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute normalization stats from a tier's train split.")
    parser.add_argument("--root", default="data/dev")
    parser.add_argument("--out", default=None, help="default: data/processed/norm_stats_<tier>.json")
    parser.add_argument("--sar-clip", nargs=2, type=float, default=[-30.0, 5.0], metavar=("LOW", "HIGH"))
    args = parser.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else Path("data/processed") / f"norm_stats_{root.name}.json"
    stats = compute_tier_stats(root, sar_clip=tuple(args.sar_clip))
    save_stats(stats, out)

    for modality in ("s1", "s2"):
        if modality in stats:
            s = stats[modality]
            print(f"{modality} ({s['n_chips']} train chips)")
            for b, m, sd in zip(s["bands"], s["mean"], s["std"]):
                print(f"  {b:<4} mean {m:10.3f}  std {sd:9.3f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
