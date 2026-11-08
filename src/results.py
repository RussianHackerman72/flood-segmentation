"""The shared results table: outputs/results.csv, one row per (experiment, seed, tier, split)."""

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.utils.paths import resolve_path

RESULTS_PATH = "outputs/results.csv"
RESULT_COLUMNS = [
    "exp", "model", "inputs", "labels", "seed", "tier", "split",
    "iou", "f1", "precision", "recall", "acc", "n_chips", "n_valid", "timestamp",
]
KEY_COLUMNS = ["exp", "seed", "tier", "split"]


def load_results(path: str | Path = RESULTS_PATH) -> pd.DataFrame:
    path = resolve_path(path)
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    return pd.read_csv(path)


def append_result(row: dict, path: str | Path = RESULTS_PATH, replace: bool = True) -> Path:
    """Add a row to the results table (creating it if needed).

    With replace=True an earlier row with the same exp/seed/tier/split is dropped
    first, so re-running an evaluation updates its row instead of duplicating it.
    """
    unknown = set(row) - set(RESULT_COLUMNS)
    if unknown:
        raise ValueError(f"unknown result column(s): {sorted(unknown)}")
    missing = [k for k in KEY_COLUMNS if k not in row]
    if missing:
        raise ValueError(f"result row needs key column(s): {missing}")

    row = {**row, "timestamp": row.get("timestamp") or datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = resolve_path(path)
    table = load_results(path)

    if replace and not table.empty:
        same = pd.Series(True, index=table.index)
        for k in KEY_COLUMNS:
            same &= table[k].astype(str) == str(row[k])
        table = table[~same]

    new = pd.DataFrame([row], columns=RESULT_COLUMNS)
    table = new if table.empty else pd.concat([table, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path


def has_result(exp: str, seed: int, tier: str, split: str, path: str | Path = RESULTS_PATH) -> bool:
    table = load_results(path)
    if table.empty:
        return False
    return bool(((table["exp"].astype(str) == exp) & (table["seed"].astype(str) == str(seed))
                 & (table["tier"].astype(str) == tier) & (table["split"].astype(str) == split)).any())


def aggregate(path: str | Path = RESULTS_PATH, metrics: tuple[str, ...] = ("iou", "f1", "precision", "recall")) -> pd.DataFrame:
    """Mean, std and number of seeds per (exp, model, inputs, tier, split)."""
    table = load_results(path)
    if table.empty:
        return table
    group = ["exp", "model", "inputs", "tier", "split"]
    agg = table.groupby(group, dropna=False)[list(metrics)].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_seeds"] = table.groupby(group, dropna=False)["seed"].nunique()
    return agg.reset_index()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Summarize outputs/results.csv as mean ± std across seeds.")
    parser.add_argument("--results", default=RESULTS_PATH)
    parser.add_argument("--tier", default=None)
    parser.add_argument("--split", default=None)
    args = parser.parse_args()

    agg = aggregate(args.results)
    if agg.empty:
        print("No results yet.")
        return
    if args.tier:
        agg = agg[agg["tier"] == args.tier]
    if args.split:
        agg = agg[agg["split"] == args.split]
    agg = agg.sort_values(["tier", "split", "iou_mean"], ascending=[True, True, False])
    print(f"{'exp':<30} {'tier':<5} {'split':<6} {'IoU':>15} {'F1':>15} seeds")
    for _, r in agg.iterrows():
        def fmt(m):
            std = r[f"{m}_std"]
            return f"{r[f'{m}_mean']:.3f} ± {std:.3f}" if pd.notna(std) else f"{r[f'{m}_mean']:.3f}        "
        print(f"{r['exp']:<30} {r['tier']:<5} {r['split']:<6} {fmt('iou'):>15} {fmt('f1'):>15} {r['n_seeds']}")


if __name__ == "__main__":
    main()
