import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from src.data.io import S2_BANDS, ChipRecord, read_label, read_tif

# Label colours: NoData grey, not water light, water blue
LABEL_CMAP = ListedColormap(["#9e9e9e", "#f2efe6", "#1f6fd1"])


def sar_to_display(db: np.ndarray, clip: tuple[float, float] = (-25.0, 0.0)) -> np.ndarray:
    """Scale a SAR band in dB to [0, 1] for display. NaN becomes 0 (black)."""
    out = (np.clip(db, clip[0], clip[1]) - clip[0]) / (clip[1] - clip[0])
    return np.nan_to_num(out, nan=0.0)


def s2_rgb(s2: np.ndarray, bands: tuple[str, str, str] = ("B4", "B3", "B2"), pct: tuple[float, float] = (2, 98)) -> np.ndarray:
    """True-colour [H, W, 3] image in [0, 1] from a 13-band S2 chip, with a percentile stretch.

    Zeros (S2 NoData) are left out of the stretch and shown black.
    """
    idx = [S2_BANDS.index(b) for b in bands]
    rgb = s2[idx].astype(np.float32)
    out = np.zeros_like(rgb)
    for c in range(3):
        band = rgb[c]
        valid = band[band > 0]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, pct)
        out[c] = np.clip((band - lo) / max(hi - lo, 1e-6), 0, 1)
        out[c][band <= 0] = 0
    return np.moveaxis(out, 0, -1)


def label_to_rgb(mask: np.ndarray) -> np.ndarray:
    """[H, W] mask in {-1, 0, 1} -> [H, W, 3] RGB in [0, 1]."""
    return LABEL_CMAP(np.clip(mask, -1, 1) + 1)[..., :3]


def show_chip(rec: ChipRecord, axes=None, sar_clip: tuple[float, float] = (-25.0, 0.0)):
    """Plot VV, VH, S2 RGB (if available) and the label side by side. Returns the axes."""
    s1, _ = read_tif(rec.s1)
    label = read_label(rec.label)
    panels = [("S1 VV", sar_to_display(s1[0], sar_clip), "gray"), ("S1 VH", sar_to_display(s1[1], sar_clip), "gray")]
    if rec.has_s2:
        s2, _ = read_tif(rec.s2, dtype=None)
        panels.append(("S2 RGB", s2_rgb(s2), None))
    panels.append(("Label", label_to_rgb(label), None))

    if axes is None:
        _, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    axes[0].text(0, -0.08, rec.chip_id, transform=axes[0].transAxes, fontsize=8, va="top")
    return axes


def chip_grid(records: list[ChipRecord], n: int = 10, sar_clip: tuple[float, float] = (-25.0, 0.0)):
    """One row per chip (VV | VH | S2 RGB | label) for the first n records. Returns the figure."""
    records = records[:n]
    if not records:
        raise ValueError("no records to plot")
    n_cols = 4 if all(r.has_s2 for r in records) else 3
    fig, axes = plt.subplots(len(records), n_cols, figsize=(3 * n_cols, 3 * len(records)), squeeze=False)
    for row, rec in zip(axes, records):
        show_chip(rec, axes=row, sar_clip=sar_clip)
    fig.tight_layout()
    return fig
