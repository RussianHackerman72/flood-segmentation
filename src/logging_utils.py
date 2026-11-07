"""Run logging: TensorBoard (optional) plus a plain history.csv that is always written."""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # training runs headless
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.viz.plots import label_to_rgb


class RunLogger:
    def __init__(self, out_dir: str | Path, backend: str = "tensorboard"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.out_dir / "history.csv"
        self.writer = None
        if backend == "tensorboard":
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=str(self.out_dir / "tb"))
        elif backend not in ("none", None):
            raise ValueError(f"unsupported logging backend {backend!r} (tensorboard | none)")

    def log_scalars(self, values: dict, step: int, prefix: str = "") -> None:
        if self.writer is None:
            return
        for k, v in values.items():
            if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                self.writer.add_scalar(f"{prefix}{k}", v, step)

    def log_epoch(self, row: dict) -> None:
        """Append one epoch to history.csv (header written on first use)."""
        new = not self.history_path.exists()
        with open(self.history_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)

    def log_prediction_grid(self, images: torch.Tensor, masks: torch.Tensor, logits: torch.Tensor, step: int, n: int = 4) -> None:
        """Input (first channel) | label | prediction for the first n samples."""
        if self.writer is None:
            return
        n = min(n, images.shape[0])
        fig, axes = plt.subplots(n, 3, figsize=(7.5, 2.5 * n), squeeze=False)
        preds = (torch.sigmoid(logits[:, 0]) > 0.5).cpu().numpy().astype(np.int16)
        for i in range(n):
            label = masks[i].cpu().numpy()
            pred = np.where(label == -1, -1, preds[i])  # show NoData in grey on the prediction too
            axes[i, 0].imshow(images[i, 0].cpu().numpy(), cmap="gray", vmin=-2.5, vmax=2.5)
            axes[i, 1].imshow(label_to_rgb(label))
            axes[i, 2].imshow(label_to_rgb(pred))
        for ax, title in zip(axes[0], ["input ch0", "label", "prediction"]):
            ax.set_title(title, fontsize=9)
        for ax in axes.ravel():
            ax.axis("off")
        fig.tight_layout()
        self.writer.add_figure("val/predictions", fig, step)
        plt.close(fig)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
