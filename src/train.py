"""Train a segmentation model from a YAML config.

    python -m src.train --config configs/experiments/dev_unet_s1.yaml
    python -m src.train --config ... --resume                 # continue an interrupted run
    python -m src.train --config ... --overfit-batch          # sanity check: memorize one batch
    python -m src.train --config ... --subset 8 --max-epochs 2 --set data.root=data/work

Outputs go to outputs/<name>_s<seed>/: config.yaml, history.csv, tb/, last.pt,
best.pt (best validation water IoU), summary.json and done.flag.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import yaml

from src.checkpoint import load_checkpoint, save_checkpoint
from src.data.loaders import build_dataloaders
from src.engine import EarlyStopping, train_one_epoch, validate
from src.logging_utils import RunLogger
from src.losses import build_loss
from src.metrics import SegMetrics
from src.models.factory import build_model, count_parameters
from src.optim import build_optimizer, build_scheduler, step_scheduler
from src.utils.config import deep_merge, load_config, save_config
from src.utils.device import amp_enabled, configure_cpu_threads, get_device
from src.utils.paths import resolve_path
from src.utils.seed import set_seed

RUN_FILES = ("last.pt", "best.pt", "history.csv", "summary.json", "done.flag", "config.yaml")


def _parse_value(text: str):
    value = yaml.safe_load(text)
    if isinstance(value, str):  # PyYAML reads '1e-3' as a string (it wants '1.0e-3')
        try:
            return float(value)
        except ValueError:
            pass
    return value


def parse_overrides(pairs: list[str]) -> dict:
    """['train.lr=1e-3', 'data.root=data/work'] -> nested dict; values parsed as YAML."""
    out: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return out


def run_dir_for(cfg: dict) -> Path:
    return resolve_path(cfg["logging"].get("out_root", "outputs")) / f"{cfg['name']}_s{cfg['seed']}"


def _fmt(x: float) -> str:
    return "  nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def overfit_one_batch(cfg: dict, steps: int = 150) -> dict:
    """Train repeatedly on a single fixed batch. A working pipeline should reach IoU near 1."""
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    configure_cpu_threads(cfg.get("cpu_threads"))
    cfg = deep_merge(cfg, {"loader": {"num_workers": 0}})
    (train_loader,) = build_dataloaders(cfg, device, splits=("train",))
    batch = next(iter(train_loader))
    images, masks = batch["image"].to(device), batch["mask"].to(device)

    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg)
    optimizer = build_optimizer(cfg, model.parameters())
    print(f"Overfitting one batch {tuple(images.shape)} on {device} for {steps} steps", flush=True)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, masks)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == 1:
            m = SegMetrics()
            m.update(logits.detach(), masks)
            print(f"  step {step:4d} | loss {loss.item():.4f} | IoU {_fmt(m.compute()['iou'])} | {time.perf_counter() - t0:.0f}s",
                  flush=True)

    model.eval()
    with torch.no_grad():
        m = SegMetrics()
        m.update(model(images), masks)
    result = {"final_loss": loss.item(), **m.compute()}
    print(f"Final (eval mode): loss {result['final_loss']:.4f} | IoU {_fmt(result['iou'])} | F1 {_fmt(result['f1'])}")
    return result


def train(cfg: dict, resume: bool = False, overwrite: bool = False, init_from: str | None = None) -> dict:
    """Full training run. Returns the summary dict (also written to summary.json)."""
    run_dir = run_dir_for(cfg)
    if (run_dir / "last.pt").exists() and not (resume or overwrite):
        raise FileExistsError(f"{run_dir} already has a run; pass --resume to continue or --overwrite to restart")
    if resume and (run_dir / "done.flag").exists():
        print(f"{run_dir.name} already finished (done.flag present); nothing to resume.")
        return json.loads((run_dir / "summary.json").read_text())
    if overwrite and not resume:
        for name in RUN_FILES:
            (run_dir / name).unlink(missing_ok=True)

    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    configure_cpu_threads(cfg.get("cpu_threads"))
    use_amp = amp_enabled(device, cfg["train"].get("amp", "auto"))
    epochs = cfg["train"]["epochs"]

    train_loader, valid_loader = build_dataloaders(cfg, device, splits=("train", "valid"))
    model = build_model(cfg).to(device)
    loss_fn = build_loss(cfg)
    optimizer = build_optimizer(cfg, model.parameters())
    scheduler = build_scheduler(cfg, optimizer, epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    stopper = EarlyStopping(cfg["train"].get("early_stopping_patience", 8), mode="max")

    start_epoch = 1
    if resume and (run_dir / "last.pt").exists():
        state = load_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, scaler, map_location=device)
        start_epoch = state["epoch"] + 1
        stopper.load_state_dict(state["extra"]["early_stopping"])
        print(f"Resuming {run_dir.name} from epoch {start_epoch} (best val IoU so far {_fmt(stopper.best)})")
    elif init_from:
        load_checkpoint(resolve_path(init_from), model, map_location=device)
        print(f"Initialized weights from {init_from}")

    save_config(cfg, run_dir)
    logger = RunLogger(run_dir, cfg["logging"].get("backend", "tensorboard"))
    log_every = cfg["logging"].get("log_images_every", 5)
    print(
        f"Run {run_dir.name} | {cfg['model']['arch']}/{cfg['model']['encoder']} | inputs {cfg['data']['inputs']} | "
        f"{count_parameters(model) / 1e6:.1f}M params | device {device} | AMP {'on' if use_amp else 'off'} | "
        f"train/valid chips {len(train_loader.dataset)}/{len(valid_loader.dataset)}"
    )

    t_start = time.perf_counter()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, train_loader, loss_fn, optimizer, device, scaler, use_amp)
        va = validate(model, valid_loader, loss_fn, device, use_amp)
        lr = optimizer.param_groups[0]["lr"]
        step_scheduler(scheduler, va["iou"])

        improved = stopper.is_improvement(va["iou"])
        stop = stopper.step(va["iou"])
        elapsed = time.perf_counter() - t0

        logger.log_scalars({k: tr[k] for k in ("loss", "iou", "f1")}, epoch, "train/")
        logger.log_scalars({k: va[k] for k in ("loss", "iou", "f1", "precision", "recall")}, epoch, "val/")
        logger.log_scalars({"lr": lr, "epoch_seconds": elapsed}, epoch, "misc/")
        logger.log_epoch({
            "epoch": epoch, "lr": lr, "seconds": round(elapsed, 1),
            "train_loss": tr["loss"], "train_iou": tr["iou"], "train_f1": tr["f1"],
            "val_loss": va["loss"], "val_iou": va["iou"], "val_f1": va["f1"],
            "val_precision": va["precision"], "val_recall": va["recall"],
        })
        if log_every and (epoch % log_every == 0 or epoch == 1):
            batch = next(iter(valid_loader))
            model.eval()
            with torch.no_grad():
                logits = model(batch["image"].to(device))
            logger.log_prediction_grid(batch["image"], batch["mask"], logits.cpu(), epoch)

        extra = {"early_stopping": stopper.state_dict()}
        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, scaler, epoch, stopper.best, cfg, extra)
        if improved:
            save_checkpoint(run_dir / "best.pt", model, None, None, None, epoch, stopper.best, cfg, extra)

        print(
            f"epoch {epoch:3d}/{epochs} | train loss {tr['loss']:.4f} IoU {_fmt(tr['iou'])} | "
            f"val loss {va['loss']:.4f} IoU {_fmt(va['iou'])} F1 {_fmt(va['f1'])} | lr {lr:.2e} | "
            f"{elapsed:.0f}s{'  *best*' if improved else ''}",
            flush=True,
        )
        if stop:
            print(f"Early stopping: no val IoU improvement for {stopper.patience} epochs.")
            break

    logger.close()
    if not (run_dir / "best.pt").exists():  # val IoU was never defined (e.g. no water in valid)
        state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        torch.save(state, run_dir / "best.pt")

    best_state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    summary = {
        "run": run_dir.name,
        "best_epoch": best_state["epoch"],
        "best_val_iou": stopper.best if math.isfinite(stopper.best) else None,
        "last_epoch": epoch,
        "train_minutes_this_session": round((time.perf_counter() - t_start) / 60, 2),
        "device": str(device),
        "params_m": round(count_parameters(model) / 1e6, 2),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "done.flag").write_text("done\n")
    print(f"Done. Best val IoU {_fmt(summary['best_val_iou'])} at epoch {summary['best_epoch']} -> {run_dir / 'best.pt'}")
    return summary


def build_cfg(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    cfg.setdefault("name", Path(args.config).stem)
    overrides = parse_overrides(args.set or [])
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.subset is not None:
        overrides.setdefault("data", {})["subset"] = args.subset
    if args.max_epochs is not None:
        overrides.setdefault("train", {})["epochs"] = args.max_epochs
    return deep_merge(cfg, overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="continue from last.pt")
    parser.add_argument("--overwrite", action="store_true", help="discard an existing run with the same name/seed")
    parser.add_argument("--subset", type=int, default=None, help="use only the first N chips per split")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--overfit-batch", action="store_true", help="sanity check on one batch, no checkpoints")
    parser.add_argument("--overfit-steps", type=int, default=150)
    parser.add_argument("--init-from", default=None, help="checkpoint to initialize weights from (fine-tuning)")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="config overrides, e.g. data.root=data/work")
    args = parser.parse_args()

    cfg = build_cfg(args)
    if args.overfit_batch:
        overfit_one_batch(cfg, args.overfit_steps)
    else:
        train(cfg, resume=args.resume, overwrite=args.overwrite, init_from=args.init_from)


if __name__ == "__main__":
    main()
