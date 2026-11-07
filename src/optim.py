import torch


def build_optimizer(cfg: dict, params) -> torch.optim.Optimizer:
    train = cfg["train"]
    name = train.get("optimizer", "adamw").lower()
    if name != "adamw":
        raise ValueError(f"unsupported optimizer {name!r} (only 'adamw')")
    return torch.optim.AdamW(params, lr=train["lr"], weight_decay=train.get("weight_decay", 0.0))


def build_scheduler(cfg: dict, optimizer: torch.optim.Optimizer, epochs: int):
    """'cosine' decays the LR over all epochs; 'plateau' halves it when val IoU stalls."""
    name = (cfg["train"].get("scheduler") or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    if name == "plateau":
        patience = max(cfg["train"].get("early_stopping_patience", 8) // 2, 1)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=patience)
    if name == "none":
        return None
    raise ValueError(f"unsupported scheduler {name!r} (cosine | plateau | none)")


def step_scheduler(scheduler, val_metric: float) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_metric)
    else:
        scheduler.step()
