"""Estimate training time on this machine, to decide where Phase 5 runs.

    python scripts/benchmark_epoch.py --config configs/experiments/dev_unet_s1.yaml
    python scripts/benchmark_epoch.py --config ... --all-archs            # U-Net vs DeepLabV3+ vs SegFormer
    python scripts/benchmark_epoch.py --config ... --set data.inputs=s1s2

Times forward+backward on synthetic batches at the training crop size, a forward
pass on full 512x512 validation chips, and real chip loading from the tier. Then
projects minutes per epoch and hours per run for each data tier. The projection
ignores early stopping, so it is an upper bound.
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src.data.dataset import Sen1Floods11Dataset, in_channels  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.models.factory import build_model, count_parameters  # noqa: E402
from src.optim import build_optimizer  # noqa: E402
from src.train import parse_overrides  # noqa: E402
from src.utils.config import deep_merge, load_config  # noqa: E402
from src.utils.device import configure_cpu_threads, get_device  # noqa: E402
from src.utils.paths import resolve_path  # noqa: E402

# Chips per split (train, valid) for each tier; "full" is the whole official HandLabeled split
TIERS = {"dev": (16, 4), "work": (100, 30), "full": (252, 89)}
ARCH_PRESETS = {
    "unet": {"model": {"arch": "unet", "encoder": "resnet34"}},
    "deeplabv3plus": {"model": {"arch": "deeplabv3plus", "encoder": "resnet34"}},
    "segformer": {"model": {"arch": "segformer", "encoder": "mit_b0"}},
}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_model(cfg: dict, device: torch.device, steps: int) -> dict:
    data = cfg["data"]
    channels = in_channels(data["inputs"], data.get("s2_bands") or [])
    crop = data.get("crop_size") or 512
    bs = cfg["loader"]["batch_size"]

    model = build_model(deep_merge(cfg, {"model": {"pretrained": None}})).to(device)  # weights don't affect speed
    loss_fn = build_loss(cfg)
    opt = build_optimizer(cfg, model.parameters())
    x = torch.randn(bs, channels, crop, crop, device=device)
    y = torch.randint(-1, 2, (bs, crop, crop), device=device)

    model.train()
    times = []
    for i in range(steps + 1):  # first step is warm-up
        _sync(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
        _sync(device)
        if i > 0:
            times.append(time.perf_counter() - t0)
    train_step = sum(times) / len(times)

    model.eval()
    xv = torch.randn(bs, channels, 512, 512, device=device)
    with torch.no_grad():
        model(xv)  # warm-up
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(2):
            model(xv)
        _sync(device)
    val_per_chip = (time.perf_counter() - t0) / (2 * bs)
    return {"train_step_s": train_step, "val_chip_s": val_per_chip, "params_m": count_parameters(model) / 1e6}


def time_loading(cfg: dict, n: int = 8) -> float | None:
    """Seconds to read + preprocess one real chip (None if the tier isn't on disk)."""
    data = cfg["data"]
    try:
        ds = Sen1Floods11Dataset(resolve_path(data["root"]), "train", data["inputs"], data.get("s2_bands"),
                                 resolve_path(data["stats"]), subset=n)
    except (FileNotFoundError, ValueError):
        return None
    t0 = time.perf_counter()
    for i in range(len(ds)):
        ds.load_image(i)
    return (time.perf_counter() - t0) / max(len(ds), 1)


def project(cfg: dict, t: dict, load_s: float) -> list[tuple]:
    bs = cfg["loader"]["batch_size"]
    workers = max(cfg["loader"].get("num_workers", 0), 1)
    epochs = cfg["train"]["epochs"]
    rows = []
    for tier, (n_train, n_valid) in TIERS.items():
        train_s = math.ceil(n_train / bs) * t["train_step_s"] + n_train * load_s / workers
        val_s = n_valid * (t["val_chip_s"] + load_s / workers)
        epoch_min = (train_s + val_s) / 60
        rows.append((tier, n_train, n_valid, epoch_min, epoch_min * epochs / 60))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=5, help="timed training steps (after 1 warm-up)")
    parser.add_argument("--all-archs", action="store_true", help="benchmark U-Net, DeepLabV3+ and SegFormer")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", default=[])
    args = parser.parse_args()

    cfg = deep_merge(load_config(args.config), parse_overrides(args.set))
    device = get_device(cfg.get("device", "auto"))
    configure_cpu_threads(cfg.get("cpu_threads"))
    load_s = time_loading(cfg)
    data = cfg["data"]
    print(f"Device {device} | torch threads {torch.get_num_threads()} | inputs {data['inputs']} | "
          f"crop {data.get('crop_size') or 512} | batch {cfg['loader']['batch_size']} | epochs {cfg['train']['epochs']}")
    print(f"Chip loading: {'n/a (tier not on disk)' if load_s is None else f'{load_s * 1000:.0f} ms/chip'}\n")

    variants = ARCH_PRESETS if args.all_archs else {cfg["model"]["arch"]: {}}
    for name, override in variants.items():
        c = deep_merge(cfg, override)
        t = time_model(c, device, args.steps)
        print(f"{name} ({c['model']['encoder']}, {t['params_m']:.1f}M params): "
              f"{t['train_step_s']:.2f} s/train step, {t['val_chip_s']:.2f} s/val chip")
        print(f"  {'tier':<5} {'train':>5} {'valid':>5} {'min/epoch':>10} {'h/run (max)':>12}")
        for tier, n_train, n_valid, epoch_min, run_h in project(c, t, load_s or 0.0):
            print(f"  {tier:<5} {n_train:>5} {n_valid:>5} {epoch_min:>10.1f} {run_h:>12.1f}")
        print()


if __name__ == "__main__":
    main()
