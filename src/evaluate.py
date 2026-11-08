"""Evaluate a trained run on a split and record it in outputs/results.csv.

    python -m src.evaluate --run outputs/e1_unet_s1_s42 --split valid test

Uses the run's frozen config.yaml and its best.pt checkpoint, on full 512x512
chips with no augmentation. Per-chip and per-country breakdowns come in Phase 6.
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.checkpoint import load_checkpoint
from src.data.dataset import Sen1Floods11Dataset
from src.data.stats import load_stats
from src.metrics import SegMetrics
from src.models.factory import build_model
from src.results import append_result
from src.utils.config import load_config
from src.utils.device import amp_enabled, get_device
from src.utils.paths import resolve_path


@torch.no_grad()
def evaluate_run(
    run_dir: str | Path,
    split: str = "test",
    checkpoint: str = "best.pt",
    results_path: str | Path | None = "outputs/results.csv",
    batch_size: int | None = None,
) -> dict:
    run_dir = resolve_path(run_dir)
    cfg = load_config(run_dir / "config.yaml", base_path=None)
    data = cfg["data"]
    device = get_device(cfg.get("device", "auto"))

    ds = Sen1Floods11Dataset(
        resolve_path(data["root"]), split, data["inputs"], data.get("s2_bands"),
        load_stats(resolve_path(data["stats"])), transform=None, subset=data.get("subset"),
        sar_clip=data.get("sar_clip"), s2_clip=data.get("s2_clip"),
    )
    loader = DataLoader(ds, batch_size=batch_size or cfg["loader"]["batch_size"], shuffle=False,
                        num_workers=cfg["loader"].get("num_workers", 0))

    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": None}}).to(device)  # weights come from the checkpoint
    state = load_checkpoint(run_dir / checkpoint, model, map_location=device)
    model.eval()

    metrics = SegMetrics()
    use_amp = amp_enabled(device, cfg["train"].get("amp", "auto"))
    for batch in loader:
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch["image"].to(device))
        metrics.update(logits.float(), batch["mask"].to(device))
    scores = metrics.compute()

    row = {
        "exp": cfg["name"],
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
    return {**row, "checkpoint_epoch": state["epoch"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained run and record it in results.csv.")
    parser.add_argument("--run", required=True, help="run folder, e.g. outputs/e1_unet_s1_s42")
    parser.add_argument("--split", nargs="+", default=["test"], choices=["train", "valid", "test", "bolivia"])
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--results", default="outputs/results.csv", help="'none' to skip writing")
    args = parser.parse_args()

    results = None if args.results.lower() == "none" else args.results
    for split in args.split:
        r = evaluate_run(args.run, split, args.checkpoint, results)
        print(f"{r['exp']} seed {r['seed']} | {split:5s} | IoU {r['iou']:.3f} F1 {r['f1']:.3f} "
              f"P {r['precision']:.3f} R {r['recall']:.3f} | {r['n_chips']} chips | best.pt epoch {r['checkpoint_epoch']}")


if __name__ == "__main__":
    main()
