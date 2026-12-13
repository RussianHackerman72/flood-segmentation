"""Cross-run analysis on the per-chip CSVs written by src.evaluate.

- collect_per_chip: stack <run>/per_chip_<split>.csv for many runs into one frame
- pool_seeds: sum each chip's counts over seeds (one row per experiment x chip)
- paired_bootstrap: is experiment A really better than B, or is it within noise?

With only ~30 test chips, a 0.005 IoU gap can come down to one or two chips. The
paired bootstrap resamples chips (the same chips for both experiments) and recomputes
the dataset-level IoU of each from summed counts, giving a confidence interval on the
difference that respects how IoU is actually computed.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import COUNT_COLUMNS, FLOOD_COUNT_COLUMNS
from src.utils.config import load_config
from src.utils.paths import resolve_path

RUN_PATTERN = re.compile(r"^(?P<exp>.+)_s(?P<seed>\d+)$")


def collect_per_chip(
    out_root: str | Path = "outputs", split: str = "test", exps: list[str] | None = None, suffix: str = "",
) -> pd.DataFrame:
    """All <out_root>/<exp>_s<seed>/per_chip_<split><suffix>.csv stacked, with exp/seed/model/inputs columns."""
    out_root = resolve_path(out_root)
    frames = []
    for csv in sorted(out_root.glob(f"*/per_chip_{split}{suffix}.csv")):
        m = RUN_PATTERN.match(csv.parent.name)
        if not m or (exps is not None and m["exp"] not in exps):
            continue
        cfg = load_config(csv.parent / "config.yaml", base_path=None)
        df = pd.read_csv(csv)
        df.insert(0, "exp", m["exp"])
        df.insert(1, "seed", int(m["seed"]))
        df.insert(2, "model", cfg["model"]["arch"])
        df.insert(3, "inputs", cfg["data"]["inputs"])
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no per_chip_{split}{suffix}.csv under {out_root}; run scripts/evaluate_all.py first")
    return pd.concat(frames, ignore_index=True)


def pool_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Sum counts over seeds per (exp, chip): each chip then counts once, with every seed's pixels."""
    counts = [c for c in COUNT_COLUMNS + FLOOD_COUNT_COLUMNS if c in df.columns]
    keep = ["exp", "model", "inputs", "chip_id", "country"]
    extra = [c for c in ("water_frac", "nodata_frac", "perm_water_frac") if c in df.columns]
    pooled = df.groupby(keep, as_index=False).agg({**{c: "sum" for c in counts}, **{c: "first" for c in extra}})
    tp, fp, fn = pooled["tp"], pooled["fp"], pooled["fn"]
    den = tp + fp + fn
    pooled["iou"] = np.where(den > 0, tp / den.where(den > 0, 1), np.nan)
    return pooled


def _iou_from_arrays(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    den = tp + fp + fn
    return np.divide(tp, den, out=np.full(tp.shape, np.nan, dtype=float), where=den > 0)


def paired_bootstrap(
    df: pd.DataFrame, exp_a: str, exp_b: str, n_boot: int = 5000, seed: int = 0, flood_only: bool = False,
) -> dict:
    """Bootstrap the dataset IoU difference A - B by resampling chips (paired, seeds pooled).

    Returns the observed difference, a 95% percentile interval and the share of resamples
    where A beats B. An interval that straddles 0 means the data can't separate them.
    """
    cols = FLOOD_COUNT_COLUMNS[:3] if flood_only else COUNT_COLUMNS[:3]
    pooled = pool_seeds(df)
    a = pooled[pooled["exp"] == exp_a].set_index("chip_id")[cols]
    b = pooled[pooled["exp"] == exp_b].set_index("chip_id")[cols]
    if a.empty or b.empty:
        raise ValueError(f"no per-chip rows for {exp_a if a.empty else exp_b}")
    chips = a.index.intersection(b.index)
    if len(chips) < len(a) or len(chips) < len(b):
        raise ValueError(f"{exp_a} and {exp_b} were scored on different chips")
    A = a.loc[chips].to_numpy(dtype=float)  # [n_chips, 3] = tp, fp, fn
    B = b.loc[chips].to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(chips), size=(n_boot, len(chips)))
    sa, sb = A[idx].sum(axis=1), B[idx].sum(axis=1)  # [n_boot, 3]
    diff = _iou_from_arrays(*sa.T) - _iou_from_arrays(*sb.T)
    observed = _iou_from_arrays(*A.sum(0)[:, None]) - _iou_from_arrays(*B.sum(0)[:, None])
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    return {
        "a": exp_a, "b": exp_b, "flood_only": flood_only, "n_chips": len(chips),
        "diff": float(observed[0]), "ci_low": float(lo), "ci_high": float(hi),
        "p_a_better": float(np.nanmean(diff > 0)),
    }


def comparison_table(df: pd.DataFrame, pairs: list[tuple[str, str]], **kwargs) -> pd.DataFrame:
    return pd.DataFrame([paired_bootstrap(df, a, b, **kwargs) for a, b in pairs])
