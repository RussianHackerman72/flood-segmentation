"""Evaluate a trained run on a split: dataset-level scores, per-chip and per-country breakdowns.

    python -m src.evaluate --run outputs/e1_unet_s1_s42 --split valid test
    python -m src.evaluate --run outputs/e3_unet_s1s2_s0 --split test --tta --results none

Uses the run's frozen config.yaml and its best.pt checkpoint, on full 512x512 chips
with no augmentation. Writes <run>/per_chip_<split>.csv (one row per chip with its
confusion counts) and appends the dataset-level row to results.csv.

Dataset-level metrics are always computed from counts summed over chips, never by
averaging per-chip IoU, so the per-chip CSV sums back up to the results.csv row.

"Flood-only" columns ignore pixels that the JRC Global Surface Water layer marks as
permanent water (JRCWaterHand == 1), so they score newly flooded water only.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.checkpoint import load_checkpoint
from src.data.dataset import Sen1Floods11Dataset
from src.data.io import ChipRecord, read_tif
from src.data.stats import load_stats
from src.metrics import confusion_counts, metrics_from_counts
from src.models.factory import build_model
from src.results import append_result
from src.utils.config import load_config
from src.utils.device import amp_enabled, get_device
from src.utils.paths import resolve_path

COUNT_COLUMNS = ["tp", "fp", "fn", "tn"]
FLOOD_COUNT_COLUMNS = [f"{c}_flood" for c in COUNT_COLUMNS]


# --------------------------------------------------------------------------- loading


def load_run(run_dir: str | Path, checkpoint: str = "best.pt", device: str | torch.device | None = None):
    """(model in eval mode, frozen config, device, checkpoint epoch) for a finished run."""
    run_dir = resolve_path(run_dir)
    cfg = load_config(run_dir / "config.yaml", base_path=None)
    device = torch.device(device) if device is not None else get_device(cfg.get("device", "auto"))
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": None}}).to(device)  # weights come from the checkpoint
    state = load_checkpoint(run_dir / checkpoint, model, map_location=device)
    model.eval()
    return model, cfg, device, state["epoch"]


def build_eval_dataset(cfg: dict, split: str) -> Sen1Floods11Dataset:
    data = cfg["data"]
    return Sen1Floods11Dataset(
        resolve_path(data["root"]), split, data["inputs"], data.get("s2_bands"),
        load_stats(resolve_path(data["stats"])), transform=None, subset=data.get("subset"),
        sar_clip=data.get("sar_clip"), s2_clip=data.get("s2_clip"),
    )


# --------------------------------------------------------------------------- prediction


def _forward_probs(model, images: torch.Tensor, tta: bool, use_amp: bool, device: torch.device) -> torch.Tensor:
    """Water probability [B, H, W]. With tta, the average over identity + horizontal/vertical/both flips."""
    flips = [(), (-1,), (-2,), (-2, -1)] if tta else [()]
    total = None
    for dims in flips:
        x = torch.flip(images, dims) if dims else images
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
        probs = torch.sigmoid(logits.float())[:, 0]
        probs = torch.flip(probs, dims) if dims else probs  # undo the flip; -1/-2 are still W/H on [B, H, W]
        total = probs if total is None else total + probs
    return total / len(flips)


@torch.no_grad()
def predict_dataset(
    model, ds: Sen1Floods11Dataset, device: torch.device, batch_size: int = 4, tta: bool = False,
    use_amp: bool = False, num_workers: int = 0,
) -> dict[str, dict[str, np.ndarray]]:
    """{chip_id: {"prob": float32 [H, W] water probability, "target": int8 [H, W] in {-1, 0, 1}}}."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = {}
    for batch in loader:
        probs = _forward_probs(model, batch["image"].to(device), tta, use_amp, device).cpu().numpy()
        targets = batch["mask"].numpy().astype(np.int8)
        for cid, p, t in zip(batch["chip_id"], probs, targets):
            out[cid] = {"prob": p.astype(np.float32), "target": t}
    return out


# --------------------------------------------------------------------------- per-chip metrics


def flood_only_mask(target: np.ndarray, jrc: np.ndarray) -> np.ndarray:
    """Copy of target with JRC permanent-water pixels (jrc == 1) set to -1 (ignored)."""
    if target.shape != jrc.shape:
        raise ValueError(f"target shape {target.shape} != JRC shape {jrc.shape}")
    out = target.copy()
    out[jrc == 1] = -1
    return out


def _with_metrics(df: pd.DataFrame, counts: list[str], suffix: str = "") -> pd.DataFrame:
    rows = [metrics_from_counts(*(int(r[c]) for c in counts)) for _, r in df[counts].iterrows()]
    for m in ("iou", "f1", "precision", "recall"):
        df[f"{m}{suffix}"] = [r[m] for r in rows]
    return df


def per_chip_metrics(
    preds: dict[str, dict[str, np.ndarray]], records: list[ChipRecord] | None = None, threshold: float = 0.5,
) -> pd.DataFrame:
    """One row per chip: confusion counts, IoU/F1/P/R, water fractions and (if JRC is there) flood-only scores.

    `records` supplies country and the JRC layer; without it country is the chip-id prefix.
    Per-chip IoU is NaN on chips with no water in either target or prediction.
    """
    by_id = {r.chip_id: r for r in records or []}
    rows = []
    for cid, p in preds.items():
        pred = (p["prob"] > threshold).astype(np.uint8)
        target = p["target"]
        valid = target != -1
        n_valid = int(valid.sum())
        tp, fp, fn, tn = confusion_counts(pred, target)
        rec = by_id.get(cid)
        row = {
            "chip_id": cid,
            "country": rec.country if rec else cid.split("_")[0],
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_valid": n_valid,
            "nodata_frac": 1 - n_valid / target.size,
            "water_frac": float((target[valid] == 1).mean()) if n_valid else np.nan,
            "pred_water_frac": float(pred[valid].mean()) if n_valid else np.nan,
        }
        if rec is not None and rec.jrc is not None:
            jrc, _ = read_tif(rec.jrc, dtype=None)
            jrc = jrc[0]
            row["perm_water_frac"] = float((jrc[valid] == 1).mean()) if n_valid else np.nan
            for name, v in zip(FLOOD_COUNT_COLUMNS, confusion_counts(pred, flood_only_mask(target, jrc))):
                row[name] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    df = _with_metrics(df, COUNT_COLUMNS)
    if set(FLOOD_COUNT_COLUMNS) <= set(df.columns) and df[FLOOD_COUNT_COLUMNS].notna().all().all():
        df = _with_metrics(df, FLOOD_COUNT_COLUMNS, suffix="_flood")
    return df


def summarize_counts(df: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame | dict:
    """Metrics from counts summed over chips (overall, or per group such as 'country').

    Includes the flood-only metrics when the per-chip frame has the *_flood counts.
    """
    flood = set(FLOOD_COUNT_COLUMNS) <= set(df.columns)

    def one(g: pd.DataFrame) -> dict:
        out = metrics_from_counts(*(int(g[c].sum()) for c in COUNT_COLUMNS))
        out["n_chips"] = len(g)
        out["water_frac"] = (out["tp"] + out["fn"]) / out["n_valid"] if out["n_valid"] else np.nan
        if flood:
            fm = metrics_from_counts(*(int(g[c].sum()) for c in FLOOD_COUNT_COLUMNS))
            out.update({f"{m}_flood": fm[m] for m in ("iou", "f1", "precision", "recall")})
        return out

    if by is None:
        return one(df)
    rows = [{**(dict(zip(by, key)) if isinstance(by, list) else {by: key}), **one(g)} for key, g in df.groupby(by)]
    return pd.DataFrame(rows)


def per_country_metrics(per_chip_df: pd.DataFrame) -> pd.DataFrame:
    """Per-country scores from summed counts (stands in for the held-out Bolivia split we don't use)."""
    return summarize_counts(per_chip_df, by="country").sort_values("iou", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- run evaluation


def evaluate_run(
    run_dir: str | Path,
    split: str = "test",
    checkpoint: str = "best.pt",
    results_path: str | Path | None = "outputs/results.csv",
    batch_size: int | None = None,
    tta: bool = False,
    per_chip: bool = True,
    device: str | torch.device | None = None,
) -> dict:
    """Score a run on one split. Writes <run>/per_chip_<split>[_tta].csv and (optionally) a results.csv row."""
    run_dir = resolve_path(run_dir)
    model, cfg, device, epoch = load_run(run_dir, checkpoint, device)
    data = cfg["data"]
    ds = build_eval_dataset(cfg, split)
    preds = predict_dataset(
        model, ds, device, batch_size=batch_size or cfg["loader"]["batch_size"], tta=tta,
        use_amp=amp_enabled(device, cfg["train"].get("amp", "auto")), num_workers=cfg["loader"].get("num_workers", 0),
    )
    chips = per_chip_metrics(preds, ds.records)
    if per_chip:
        chips.to_csv(run_dir / f"per_chip_{split}{'_tta' if tta else ''}.csv", index=False)
    scores = summarize_counts(chips)

    row = {
        "exp": cfg["name"] + ("+tta" if tta else ""),
        "model": f"{cfg['model']['arch']}/{cfg['model']['encoder']}",
        "inputs": data["inputs"],
        "labels": data.get("labels", "hand"),
        "seed": cfg["seed"],
        "tier": Path(data["root"]).name,
        "split": split,
        **{k: scores[k] for k in ("iou", "f1", "precision", "recall", "acc", "n_valid")},
        "n_chips": len(ds),
    }
    if results_path is not None:
        append_result(row, results_path)
    extra = {k: scores[k] for k in ("iou_flood", "f1_flood") if k in scores}
    return {**row, **extra, "checkpoint_epoch": epoch}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained run and record it in results.csv.")
    parser.add_argument("--run", required=True, help="run folder, e.g. outputs/e1_unet_s1_s42")
    parser.add_argument("--split", nargs="+", default=["test"], choices=["train", "valid", "test", "bolivia"])
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--results", default="outputs/results.csv", help="'none' to skip writing")
    parser.add_argument("--tta", action="store_true", help="average over flips (recorded as <exp>+tta)")
    parser.add_argument("--device", default=None, help="e.g. cpu; default follows the run's config")
    args = parser.parse_args()

    results = None if args.results.lower() == "none" else args.results
    for split in args.split:
        r = evaluate_run(args.run, split, args.checkpoint, results, tta=args.tta, device=args.device)
        flood = f" | flood-only IoU {r['iou_flood']:.3f}" if "iou_flood" in r else ""
        print(f"{r['exp']} seed {r['seed']} | {split:5s} | IoU {r['iou']:.3f} F1 {r['f1']:.3f} "
              f"P {r['precision']:.3f} R {r['recall']:.3f}{flood} | {r['n_chips']} chips | best.pt epoch {r['checkpoint_epoch']}")


if __name__ == "__main__":
    main()
