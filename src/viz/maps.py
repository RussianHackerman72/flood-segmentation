"""Figures for the Indonesia case study: SAR with water overlays, before/during/after, flood change.

Masks follow src.predict: 0 dry, 1 water, 255 NoData. Change maps use
src.predict.CHANGE_CLASSES. Scenes are thinned to at most `max_px` pixels per side
for display only (areas are always computed on the full-resolution masks).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.data.io import read_tif
from src.predict import CHANGE_CLASSES, MASK_NODATA, S1_EXPORT_NODATA, area_km2
from src.viz.plots import ERROR_COLORS, GRID, INK_2, _hex_rgb, sar_to_display

WATER_COLOR = ERROR_COLORS["tp"]       # same blue as "water, correct" in the error maps
NODATA_COLOR = ERROR_COLORS["nodata"]
CHANGE_COLORS = {
    0: "#f2efe6",        # dry
    1: "#1b3a5c",        # permanent / already water (navy)
    2: "#eb6834",        # new flood water (orange)
    3: "#eda100",        # water receded (yellow)
    MASK_NODATA: NODATA_COLOR,
}
S1_BAND_INDEX = {"VV": 0, "VH": 1}


def _stride(shape, max_px: int | None) -> int:
    return 1 if not max_px else max(1, int(np.ceil(max(shape) / max_px)))


def _extent(transform, shape):
    """(left, right, bottom, top) for imshow, so axes read in lon/lat (or map units)."""
    a, _, c, _, e, f = tuple(transform)[:6]
    h, w = shape
    return (c, c + a * w, f + e * h, f)


def read_sar_db(path, band: str = "VH") -> tuple[np.ndarray, dict]:
    """One S1 band in dB with NoData as NaN."""
    arr, profile = read_tif(path)
    x = arr[S1_BAND_INDEX[band]]
    nd = profile.get("nodata")
    if nd is not None and np.isfinite(nd):
        x[x == nd] = np.nan
    x[x <= S1_EXPORT_NODATA] = np.nan
    return x, profile


def overlay_mask(sar_img: np.ndarray, mask: np.ndarray, color: str = WATER_COLOR, alpha: float = 0.65,
                 clip: tuple[float, float] = (-25.0, 0.0)) -> np.ndarray:
    """[H, W, 3] RGB: SAR (dB) in grey with water (mask == 1) tinted `color`; NoData (255) in grey."""
    if sar_img.shape != mask.shape:
        raise ValueError(f"SAR {sar_img.shape} and mask {mask.shape} differ in shape")
    grey = sar_to_display(sar_img, clip)
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    water = mask == 1
    rgb[water] = (1 - alpha) * rgb[water] + alpha * _hex_rgb(color)
    rgb[mask == MASK_NODATA] = _hex_rgb(NODATA_COLOR)
    return rgb


def change_to_rgb(change: np.ndarray) -> np.ndarray:
    """[H, W] change classes -> [H, W, 3] RGB with CHANGE_COLORS."""
    rgb = np.zeros(change.shape + (3,), dtype=np.float32)
    for cls, color in CHANGE_COLORS.items():
        rgb[change == cls] = _hex_rgb(color)
    return rgb


def _style_map(ax, title: str | None = None) -> None:
    ax.set_title(title or "", fontsize=9, color="#0b0b0b", loc="left")
    ax.tick_params(labelsize=7, colors=INK_2, length=2)
    for s in ax.spines.values():
        s.set_color(GRID)


def plot_before_during_after(sar_paths: dict, mask_paths: dict, band: str = "VH", max_px: int | None = 1500,
                             title: str | None = None, clip: tuple[float, float] = (-25.0, 0.0)):
    """Two rows per phase column: S1 backscatter, then the predicted water on top of it.

    `sar_paths` / `mask_paths`: {phase: path}, in display order (e.g. before, during, after).
    Each panel title carries that date's water area in km2.
    """
    phases = list(sar_paths)
    fig, axes = plt.subplots(2, len(phases), figsize=(3.6 * len(phases), 7.2), squeeze=False,
                             constrained_layout=True)
    for j, phase in enumerate(phases):
        sar, profile = read_sar_db(sar_paths[phase], band)
        k = _stride(sar.shape, max_px)
        ext = _extent(profile["transform"], sar.shape)
        axes[0, j].imshow(sar_to_display(sar[::k, ::k], clip), cmap="gray", vmin=0, vmax=1, extent=ext)
        _style_map(axes[0, j], f"{phase}: S1 {band}")
        if phase in mask_paths:
            m, mp = read_tif(mask_paths[phase], dtype=None)
            m = m[0]
            km2 = area_km2(m == 1, mp["transform"], mp["crs"])
            axes[1, j].imshow(overlay_mask(sar[::k, ::k], m[::k, ::k], clip=clip), extent=ext)
            _style_map(axes[1, j], f"{phase}: water {km2:,.1f} km²")
        else:
            axes[1, j].axis("off")
    handles = [Patch(facecolor=WATER_COLOR, label="Predicted water"),
               Patch(facecolor=NODATA_COLOR, label="NoData")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig


def flood_change_map(before: np.ndarray, during: np.ndarray, transform=None, crs=None,
                     permanent: np.ndarray | None = None, ax=None, max_px: int | None = 2000,
                     title: str | None = "Flood change"):
    """Map of new flood water vs. water that was already there (or JRC permanent water).

    `before` / `during`: masks (0/1/255) on the same grid. With a transform the axes are
    in map coordinates and the legend carries each class's area in km2. Returns (fig, ax, change).
    """
    from src.predict import change_classes

    change = change_classes(before, during, permanent)
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 6.5), constrained_layout=True)
    else:
        fig = ax.figure
    k = _stride(change.shape, max_px)
    ext = _extent(transform, change.shape) if transform is not None else None
    ax.imshow(change_to_rgb(change[::k, ::k]), extent=ext, interpolation="nearest")
    _style_map(ax, title)

    handles = []
    for cls in (2, 1, 3):
        label = CHANGE_CLASSES[cls]
        if transform is not None:
            label += f" ({area_km2(change == cls, transform, crs):,.1f} km²)"
        handles.append(Patch(facecolor=CHANGE_COLORS[cls], edgecolor=GRID, label=label))
    handles.append(Patch(facecolor=CHANGE_COLORS[MASK_NODATA], edgecolor=GRID, label="NoData"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    return fig, ax, change


# --------------------------------------------------------------------------- case-study figures

RAIN_COLOR = "#9e9e9b"


def plot_water_timeline(table, rain, events: dict | None = None, value: str = "water_outside_permanent_km2",
                        title: str | None = None):
    """Water extent per radar date (points + line) over daily rainfall bars, with event markers.

    `table`: src.case_study.water_table output (needs 'date' and `value`).
    `rain`: src.case_study.load_rainfall output. `events`: {label: date} drawn as vertical lines.
    """
    import pandas as pd

    fig, ax_r = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    ax_r.bar(rain["date"], rain["rain_mm"], width=0.9, color=RAIN_COLOR, alpha=0.6, label="Daily rain (CHIRPS)")
    ax_r.set_ylabel("Rain (mm/day)", fontsize=8, color=INK_2)
    if len(rain) and rain["rain_mm"].max() > 0:
        ax_r.set_ylim(0, rain["rain_mm"].max() * 2.2)   # bars in the lower half, clear of the water labels
    ax_w = ax_r.twinx()
    t = table.dropna(subset=["date"]).sort_values("date")
    dates = pd.to_datetime(t["date"])
    vals = list(t[value])
    ax_w.plot(dates, vals, color=WATER_COLOR, lw=1.8, marker="o", ms=5, zorder=3,
              label="Water outside permanent water")
    for i, (d, v, ph) in enumerate(zip(dates, vals, t["phase"])):
        # label below a point that is a local dip (the line comes down into it from both sides)
        below = 0 < i < len(vals) - 1 and v < vals[i - 1] and v < vals[i + 1]
        ax_w.annotate(f"{ph}\n{v:,.0f} km²", (d, v), textcoords="offset points", xytext=(0, -10 if below else 8),
                      ha="center", va="top" if below else "bottom", fontsize=7, color=INK_2, zorder=4,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax_w.set_ylabel("Water (km²)", fontsize=8, color=WATER_COLOR)
    ax_w.set_ylim(0, max(vals) * 1.35 if vals else 1)
    for label, d in (events or {}).items():
        ax_r.axvline(pd.Timestamp(d), color=CHANGE_COLORS[2], lw=1.2, ls="--")
        ax_w.text(pd.Timestamp(d), 0.99, f" {label}", transform=ax_w.get_xaxis_transform(), fontsize=7,
                  color=CHANGE_COLORS[2], va="top", ha="left", zorder=4)
    for ax in (ax_r, ax_w):
        ax.tick_params(labelsize=7, colors=INK_2)
        for s in ax.spines.values():
            s.set_color(GRID)
    ax_r.yaxis.label.set_color(INK_2)
    h1, l1 = ax_r.get_legend_handles_labels()
    h2, l2 = ax_w.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="outside lower center", ncol=2, fontsize=7, frameon=False)
    if title:
        ax_r.set_title(title, fontsize=10, loc="left")
    return fig


def plot_s1_s2_check(s2_rgb: np.ndarray, cloud: np.ndarray, panels: dict, max_px: int | None = 1200,
                     extent=None, title: str | None = None):
    """Optical true colour and clouds, then water masks side by side (S2 model, NDWI, S1 dates...).

    `panels`: {title: mask (0/1/255)}; NoData (incl. masked clouds) is grey.
    """
    n = 2 + len(panels)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False, constrained_layout=True)
    k = _stride(cloud.shape, max_px)
    axes = axes.ravel()
    kr = _stride(s2_rgb.shape[:2], max_px)  # the RGB may already be thinned, so stride it on its own size
    axes[0].imshow(s2_rgb[::kr, ::kr], extent=extent)
    _style_map(axes[0], "S2 true colour")
    axes[1].imshow(cloud[::k, ::k], cmap="gray", vmin=0, vmax=1, extent=extent, interpolation="nearest")
    _style_map(axes[1], f"S2 clouds ({cloud.mean():.0%} of the area)")
    palette = {0: _hex_rgb(CHANGE_COLORS[0]), 1: _hex_rgb(WATER_COLOR), MASK_NODATA: _hex_rgb(NODATA_COLOR)}
    for ax, (name, m) in zip(axes[2:], panels.items()):
        m = np.asarray(m)[::k, ::k]
        rgb = np.zeros(m.shape + (3,), np.float32)
        for v, c in palette.items():
            rgb[m == v] = c
        ax.imshow(rgb, extent=extent, interpolation="nearest")
        _style_map(ax, name)
    for ax in axes[n:]:
        ax.axis("off")
    fig.legend(handles=[Patch(facecolor=WATER_COLOR, label="Water"), Patch(facecolor=CHANGE_COLORS[0], label="Dry"),
                        Patch(facecolor=NODATA_COLOR, label="Cloud / NoData")],
               loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.03))
    if title:
        fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    return fig
