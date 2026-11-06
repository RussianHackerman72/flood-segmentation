"""Spatial augmentation, applied jointly to image and mask (albumentations, HWC layout).

Only geometric transforms: flips and 90-degree rotations keep SAR statistics
intact, so there is deliberately no colour/brightness jitter.
"""

import albumentations as A


def build_train_transforms(cfg: dict) -> A.Compose:
    data = cfg["data"]
    ops = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ]
    crop = data.get("crop_size")
    if crop:
        ops.append(A.RandomCrop(height=crop, width=crop, p=1.0))
    return A.Compose(ops, seed=cfg.get("seed"))


def build_eval_transforms(cfg: dict) -> None:
    """Evaluation always uses the full, untouched 512x512 chip."""
    return None
