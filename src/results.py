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
