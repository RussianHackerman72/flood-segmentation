"""One epoch of training / validation. Device-agnostic; mixed precision only on CUDA."""

import math

import torch

from src.metrics import SegMetrics


def _autocast(device: torch.device, amp: bool):
    return torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda")


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    loss_fn,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    amp: bool = False,
    max_steps: int | None = None,
) -> dict:
    """Returns mean loss plus train-set metrics (on the augmented crops)."""
    model.train()
    metrics = SegMetrics()
    total_loss, steps = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            logits = model(images)
            loss = loss_fn(logits, masks)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss {loss.item()} at step {steps}")

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        steps += 1
        metrics.update(logits.detach().float(), masks)
        if max_steps is not None and steps >= max_steps:
            break

    out = metrics.compute()
    out["loss"] = total_loss / max(steps, 1)
    out["steps"] = steps
    return out


@torch.no_grad()
def validate(model: torch.nn.Module, loader, loss_fn, device: torch.device, amp: bool = False) -> dict:
    """Mean loss and dataset-level metrics over the whole loader (full-size chips)."""
    model.eval()
    metrics = SegMetrics()
    total_loss, batches = 0.0, 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with _autocast(device, amp):
            logits = model(images)
            loss = loss_fn(logits, masks)
        total_loss += loss.item()
        batches += 1
        metrics.update(logits.float(), masks)
    out = metrics.compute()
    out["loss"] = total_loss / max(batches, 1)
    return out


class EarlyStopping:
    """Stops after `patience` epochs without improvement. NaN never counts as an improvement."""

    def __init__(self, patience: int, mode: str = "max", min_delta: float = 0.0):
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = -math.inf if mode == "max" else math.inf
        self.bad_epochs = 0

    def is_improvement(self, value: float) -> bool:
        if value is None or math.isnan(value):
            return False
        if self.mode == "max":
            return value > self.best + self.min_delta
        return value < self.best - self.min_delta

    def step(self, value: float) -> bool:
        """Record an epoch's value. Returns True when training should stop."""
        if self.is_improvement(value):
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience

    def state_dict(self) -> dict:
        return {"best": self.best, "bad_epochs": self.bad_epochs}

    def load_state_dict(self, state: dict) -> None:
        self.best = state["best"]
        self.bad_epochs = state["bad_epochs"]
