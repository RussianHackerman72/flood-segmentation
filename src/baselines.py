"""Non-learned baselines, scored with the same metrics code as the models.

    python -m src.baselines --root data/dev --split test valid

- Otsu (global + median filter): the VH band (dB) is despeckled with a median filter, then ONE
  Otsu threshold fitted on the tier's train split is applied to every chip; pixels below it
  are water. This is the main classical baseline.
- Otsu (global): the same without the speckle filter.
- Otsu (per chip): a fresh threshold for every chip. Kept for comparison: it always splits a
  chip into two classes, so chips with little or no water get large false-positive areas.
- All-dry: predicts "no water" everywhere; shows why accuracy is a misleading metric.
- Provided Otsu: the dataset's own S1OtsuLabelHand masks, when that layer was fetched. These
  thresholds were fitted on whole flood-event scenes, which chips alone can't reproduce,
  so they are a reference point rather than a like-for-like baseline.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from skimage.filters import threshold_otsu

from src.data.io import S1_BANDS, ChipRecord, load_split, read_label, read_tif
from src.metrics import SegMetrics
from src.results import append_result
from src.utils.paths import resolve_path

# Picked on the dev VALID split (never on test): valid IoU 0.42 (none), 0.47 (3), 0.52 (5),
# 0.54 (7), 0.56 (9), 0.57 (11). Gains flatten past 9, and bigger windows erase thin rivers.
# Re-check on the working tier's valid split.
DEFAULT_MEDIAN_SIZE = 9


def despeckle(band_db: np.ndarray, size: int | None) -> np.ndarray:
    """Median filter (size x size) to suppress SAR speckle. NaN pixels stay NaN.

    NaNs are temporarily filled with the chip median so they don't spread into
    their neighbours; size None or 1 returns the band unchanged.
    """
    if size is None or size <= 1:
        return band_db
    finite = np.isfinite(band_db)
    if not finite.any():
        return band_db
    filled = np.where(finite, band_db, np.median(band_db[finite])).astype(np.float32)
    out = median_filter(filled, size=size)
    out[~finite] = np.nan
    return out


def load_band(rec: ChipRecord, band: str = "VH", median_size: int | None = None) -> np.ndarray:
    """One S1 band of a chip in dB, optionally despeckled."""
    return despeckle(read_tif(rec.s1)[0][S1_BANDS.index(band)], median_size)


def otsu_threshold(band_db: np.ndarray, clip: tuple[float, float] | None = (-30.0, 5.0)) -> float | None:
    """Otsu threshold over the finite pixels of one SAR band; None if there are too few values."""
    values = band_db[np.isfinite(band_db)]
    if clip is not None:
        values = np.clip(values, clip[0], clip[1])
    if values.size < 2 or values.min() == values.max():
        return None
    return float(threshold_otsu(values))


def fit_global_threshold(
    records: list[ChipRecord],
    band: str = "VH",
    clip: tuple[float, float] | None = (-30.0, 5.0),
    sample_per_chip: int = 50_000,
    seed: int = 0,
    median_size: int | None = None,
) -> float:
    """One Otsu threshold over pixels pooled from all given chips (use the TRAIN split).

    Pixels are subsampled per chip so memory stays small on larger tiers. Use the
    same median_size here as when the threshold is applied.
    """
    rng = np.random.default_rng(seed)
    pooled = []
    for rec in records:
        values = load_band(rec, band, median_size)
        values = values[np.isfinite(values)]
        if values.size > sample_per_chip:
            values = rng.choice(values, sample_per_chip, replace=False)
        pooled.append(values)
    t = otsu_threshold(np.concatenate(pooled), clip) if pooled else None
    if t is None:
        raise ValueError("not enough valid S1 pixels to fit a threshold")
    return t


def water_below(vh_db: np.ndarray, threshold: float | None) -> np.ndarray:
    """uint8 water mask: finite pixels below the threshold. NaN pixels are predicted dry."""
    if threshold is None:
        return np.zeros(vh_db.shape, dtype=np.uint8)
    with np.errstate(invalid="ignore"):
        return (np.isfinite(vh_db) & (vh_db < threshold)).astype(np.uint8)


def otsu_from_vh(vh_db: np.ndarray, clip: tuple[float, float] | None = (-30.0, 5.0)) -> np.ndarray:
    """Water mask (uint8 0/1) from a VH band in dB using this chip's own Otsu threshold."""
    return water_below(vh_db, otsu_threshold(vh_db, clip))


def _score(records: list[ChipRecord], predict) -> dict:
    metrics = SegMetrics()
    for rec in records:
        label = read_label(rec.label)
        metrics.update(predict(rec, label)[None], label[None])
    out = metrics.compute()
    out["n_chips"] = len(records)
    return out


def score_otsu(
    records: list[ChipRecord],
    threshold: float | None = None,
    band: str = "VH",
    clip=(-30.0, 5.0),
    median_size: int | None = None,
) -> dict:
    """Global threshold if one is given (fit it with fit_global_threshold on train), else per chip."""
    if threshold is None:
        return _score(records, lambda rec, _: otsu_from_vh(load_band(rec, band, median_size), clip))
    out = _score(records, lambda rec, _: water_below(load_band(rec, band, median_size), threshold))
    out["threshold"] = threshold
    return out


def score_all_dry(records: list[ChipRecord]) -> dict:
    return _score(records, lambda _, label: np.zeros(label.shape, dtype=np.uint8))


def score_provided_otsu(records: list[ChipRecord]) -> dict | None:
    """Scores S1OtsuLabelHand (its -1 NoData counts as 'not water'); None if the layer is missing."""
    if not records or any(r.otsu is None for r in records):
        return None
    return _score(records, lambda rec, _: (read_label(rec.otsu) == 1).astype(np.uint8))


def run_baselines(
    root: str | Path,
    splits: list[str],
    results_path: str | Path | None = "outputs/results.csv",
    median_size: int = DEFAULT_MEDIAN_SIZE,
) -> list[dict]:
    """Score every baseline on each split; optionally write rows to the results table.

    Global Otsu thresholds are always fitted on the tier's train split, with and
    without the median speckle filter.
    """
    root = resolve_path(root)
    train = load_split(root, "train")
    threshold = fit_global_threshold(train)
    threshold_med = fit_global_threshold(train, median_size=median_size)
    baselines = {
        f"baseline_otsu_vh_global_med{median_size}": (
            f"otsu_vh_global_med{median_size}", "s1",
            lambda recs: score_otsu(recs, threshold_med, median_size=median_size),
        ),
        "baseline_otsu_vh_global": ("otsu_vh_global", "s1", lambda recs: score_otsu(recs, threshold)),
        "baseline_otsu_vh_chip": ("otsu_vh_chip", "s1", score_otsu),
        "baseline_all_dry": ("all_dry", "none", score_all_dry),
        "baseline_otsu_provided": ("otsu_provided", "s1", score_provided_otsu),
    }
    rows = []
    for split in splits:
        records = load_split(root, split)
        for exp, (model, inputs, fn) in baselines.items():
            scores = fn(records)
            if scores is None:
                continue
            row = {
                "exp": exp, "model": model, "inputs": inputs, "labels": "none", "seed": 0,
                "tier": root.name, "split": split,
                **{k: scores[k] for k in ("iou", "f1", "precision", "recall", "acc", "n_chips", "n_valid")},
            }
            rows.append(row)
            if results_path is not None:
                append_result(row, results_path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the Otsu and all-dry baselines.")
    parser.add_argument("--root", default="data/dev")
    parser.add_argument("--split", nargs="+", default=["test"], choices=["train", "valid", "test", "bolivia"])
    parser.add_argument("--results", default="outputs/results.csv", help="'none' to skip writing")
    parser.add_argument("--median-size", type=int, default=DEFAULT_MEDIAN_SIZE, help="speckle filter window (pixels)")
    args = parser.parse_args()

    results = None if args.results.lower() == "none" else args.results
    rows = run_baselines(args.root, args.split, results, median_size=args.median_size)
    print(f"{'baseline':<30} {'split':<6} {'IoU':>6} {'F1':>6} {'Prec':>6} {'Rec':>6} {'Acc':>6} chips")
    for r in rows:
        print(f"{r['exp']:<30} {r['split']:<6} {r['iou']:6.3f} {r['f1']:6.3f} {r['precision']:6.3f} "
              f"{r['recall']:6.3f} {r['acc']:6.3f} {r['n_chips']}")
    if results:
        print(f"\nWritten to {resolve_path(results)}")


if __name__ == "__main__":
    main()
