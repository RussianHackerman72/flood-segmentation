import torch
from torch.utils.data import DataLoader

from src.data.dataset import Sen1Floods11Dataset
from src.data.stats import load_stats
from src.data.transforms import build_eval_transforms, build_train_transforms
from src.utils.paths import resolve_path


def build_datasets(cfg: dict, splits: tuple[str, ...] = ("train", "valid", "test")) -> dict[str, Sen1Floods11Dataset]:
    """One dataset per split; augmentation only on train. Stats are loaded once and shared."""
    data = cfg["data"]
    stats = load_stats(resolve_path(data["stats"]))
    datasets = {}
    for split in splits:
        transform = build_train_transforms(cfg) if split == "train" else build_eval_transforms(cfg)
        datasets[split] = Sen1Floods11Dataset(
            root=resolve_path(data["root"]),
            split=split,
            inputs=data["inputs"],
            s2_bands=data.get("s2_bands"),
            stats=stats,
            transform=transform,
            subset=data.get("subset"),
            sar_clip=data.get("sar_clip"),
            s2_clip=data.get("s2_clip"),
        )
    return datasets


def build_dataloaders(
    cfg: dict, device: torch.device | None = None, splits: tuple[str, ...] = ("train", "valid", "test")
) -> tuple[DataLoader, ...]:
    """One loader per requested split, in the order given. Train is shuffled; others keep a fixed order.

    Training asks only for ("train", "valid") so the test split is never touched while fitting.
    """
    datasets = build_datasets(cfg, splits)
    loader_cfg = cfg["loader"]
    batch_size = loader_cfg["batch_size"]
    workers = loader_cfg.get("num_workers", 0)
    common = {
        "num_workers": workers,
        "pin_memory": device is not None and device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    generator = torch.Generator().manual_seed(cfg.get("seed", 0))

    loaders = []
    for split in splits:
        ds = datasets[split]
        if split == "train":
            loaders.append(DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=len(ds) > batch_size,  # avoid a 1-sample last batch, but never drop everything
                generator=generator,
                **common,
            ))
        else:
            loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=False, **common))
    return tuple(loaders)
