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


def s2_rgb(s2: np.ndarray, bands: tuple[str, str, str] = ("B4", "B3", "B2"), pct: tuple[float, float] = (2, 98),
           exclude: np.ndarray | None = None) -> np.ndarray:
    """True-colour [H, W, 3] image in [0, 1] from a 13-band S2 chip, with a percentile stretch.

    Zeros (S2 NoData) are left out of the stretch and shown black. `exclude` ([H, W] bool,
    e.g. a cloud mask) is also left out of the stretch, so bright clouds don't darken the
    ground; those pixels are still drawn (saturated).
    """
    idx = [S2_BANDS.index(b) for b in bands]
    rgb = s2[idx].astype(np.float32)
    out = np.zeros_like(rgb)
    keep = np.ones(rgb.shape[1:], bool) if exclude is None else ~np.asarray(exclude, bool)
    for c in range(3):
        band = rgb[c]
        valid = band[(band > 0) & keep]
        if valid.size == 0:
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


# =========================================================================== Phase 6: results figures
# Colours: experiments keep a fixed slot (never re-ordered by rank); baselines are neutral grey.
# The TP/FP/FN trio was checked with the dataviz palette validator (CVD-separated); the
# figures always carry a legend, so colour is never the only cue.

EXP_COLORS = {
    "e1_unet_s1": "#2a78d6",     # blue
    "e2_unet_s2": "#eb6834",     # orange
    "e3_unet_s1s2": "#1baf7a",   # aqua
    "e4_deeplab": "#eda100",     # yellow
    "e5_segformer": "#e87ba4",   # magenta
}
EXP_LABELS = {
    "e1_unet_s1": "U-Net · S1",
    "e2_unet_s2": "U-Net · S2",
    "e3_unet_s1s2": "U-Net · S1+S2",
    "e4_deeplab": "DeepLabV3+ · S1+S2",
    "e5_segformer": "SegFormer · S1+S2",
    "baseline_otsu_vh_global_med9": "Otsu VH (median 9×9)",
    "baseline_otsu_provided": "Otsu (dataset-provided)",
    "baseline_otsu_vh_global": "Otsu VH (global)",
    "baseline_otsu_vh_chip": "Otsu VH (per chip)",
    "baseline_all_dry": "All dry",
}
BASELINE_COLOR = "#9e9e9b"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

# error_map classes: NoData, TN, TP, FP, FN
ERROR_COLORS = {"nodata": "#9e9e9e", "tn": "#f2efe6", "tp": "#2a78d6", "fp": "#eb6834", "fn": "#1baf7a"}
ERROR_LABELS = {"tp": "Water, correct (TP)", "fp": "False alarm (FP)", "fn": "Missed water (FN)",
                "tn": "Dry, correct (TN)", "nodata": "No label"}


def exp_label(exp: str) -> str:
    return EXP_LABELS.get(exp, exp)


def exp_color(exp: str) -> str:
    return EXP_COLORS.get(exp, BASELINE_COLOR)


def _hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255.0


def _style(ax) -> None:
    """Recessive axes: no top/right spines, light grid behind the data, secondary-ink ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def error_map(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[H, W, 3] RGB: TP blue, FP orange, FN aqua, TN off-white, NoData (target == -1) grey."""
    pred = np.asarray(pred).astype(bool)
    target = np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {pred.shape} != target shape {target.shape}")
    out = np.empty(target.shape + (3,), dtype=np.float32)
    water = target == 1
    classes = {
        "tn": ~pred & (target == 0), "tp": pred & water, "fp": pred & (target == 0),
        "fn": ~pred & water, "nodata": target == -1,
    }
    for name, where in classes.items():
        out[where] = _hex_rgb(ERROR_COLORS[name])
    return out


def error_legend_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=ERROR_COLORS[k], edgecolor=GRID, label=ERROR_LABELS[k]) for k in ("tp", "fp", "fn", "tn", "nodata")]


def qualitative_grid(
    records: list[ChipRecord],
    preds_by_model: dict[str, dict[str, dict[str, np.ndarray]]],
    threshold: float = 0.5,
    sar_clip: tuple[float, float] = (-25.0, 0.0),
):
    """One row per chip: S1 VH | S2 RGB | label | error map for each model.

    preds_by_model maps a column title to predict_dataset() output ({chip_id: {"prob", "target"}}).
    """
    if not records:
        raise ValueError("no records to plot")
    n_cols = 3 + len(preds_by_model)
    fig, axes = plt.subplots(len(records), n_cols, figsize=(2.3 * n_cols, 2.3 * len(records) + 0.6), squeeze=False)
    for row, rec in zip(axes, records):
        s1, _ = read_tif(rec.s1)
        label = read_label(rec.label)
        panels = [("S1 VH", sar_to_display(s1[1], sar_clip), "gray")]
        panels.append(("S2 RGB", s2_rgb(read_tif(rec.s2, dtype=None)[0]), None) if rec.has_s2 else ("S2 RGB", np.zeros_like(label, dtype=float), "gray"))
        panels.append(("Label", label_to_rgb(label), None))
        for title, preds in preds_by_model.items():
            p = preds[rec.chip_id]
            panels.append((title, error_map(p["prob"] > threshold, p["target"]), None))
        for ax, (title, img, cmap) in zip(row, panels):
            ax.imshow(img, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        row[0].set_ylabel(rec.chip_id, fontsize=8, color=INK_2)
    for ax, (title, *_ ) in zip(axes[0], panels):
        ax.set_title(title, fontsize=9, color=INK)
    fig.legend(handles=error_legend_handles(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def best_worst_chips(per_chip_df, k: int = 3, metric: str = "iou", min_water_frac: float = 0.0):
    """(best k, worst k) chips by a per-chip metric. Chips where it is NaN (no water anywhere) are left out.

    min_water_frac drops chips with almost no water, whose IoU swings on a handful of pixels.
    """
    df = per_chip_df[per_chip_df[metric].notna()]
    if min_water_frac > 0:
        df = df[df["water_frac"] >= min_water_frac]
    df = df.sort_values(metric, ascending=False)
    return df.head(k), df.tail(k).iloc[::-1]


def results_bar_chart(agg_df, metric: str = "iou", order: list[str] | None = None, title: str | None = None):
    """Horizontal bars of mean metric per experiment with ±1 std (across seeds) whiskers; baselines in grey.

    agg_df is src.results.aggregate() filtered to one tier and split.
    """
    df = agg_df.set_index("exp")
    order = [e for e in (order or df.sort_values(f"{metric}_mean").index.tolist()) if e in df.index]
    means = df.loc[order, f"{metric}_mean"].to_numpy()
    stds = np.nan_to_num(df.loc[order, f"{metric}_std"].to_numpy())
    colors = [exp_color(e) for e in order]

    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(order) + 0.9))
    y = np.arange(len(order))
    ax.barh(y, means, height=0.62, color=colors, edgecolor="white", linewidth=2)
    spread = stds > 0  # single-run rows (baselines) get no whisker
    ax.errorbar(means[spread], y[spread], xerr=stds[spread], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
    for yi, m, s in zip(y, means, stds):
        ax.text(m + s + 0.01, yi, f"{m:.3f}" + (f" ± {s:.3f}" if s > 0 else ""), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [exp_label(e) for e in order], fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{metric.upper()} (water)", fontsize=9, color=INK_2)
    _style(ax)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    return fig


def group_metric_chart(df, group: str, series: str = "exp", metric: str = "iou", title: str | None = None,
                       group_order: list[str] | None = None):
    """Grouped horizontal bars: one group per `group` value (e.g. country), one bar per `series` (e.g. exp).

    df has columns group, series, metric (e.g. summarize_counts(..., by=["exp", "country"])).
    """
    groups = group_order or df[group].drop_duplicates().tolist()
    names = df[series].drop_duplicates().tolist()
    h = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(6.4, 0.16 * len(groups) * len(names) + 1.4))
    for i, name in enumerate(names):
        sub = df[df[series] == name].set_index(group).reindex(groups)
        y = np.arange(len(groups)) + (i - (len(names) - 1) / 2) * h
        ax.barh(y, sub[metric].to_numpy(), height=h, color=exp_color(name), edgecolor="white", linewidth=1.5,
                label=exp_label(name))
    ax.set_yticks(np.arange(len(groups)), groups, fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{metric.upper()} (water)", fontsize=9, color=INK_2)
    _style(ax)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=len(names))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def paired_chip_scatter(pooled_df, exp_x: str, exp_y: str, metric: str = "iou", size_col: str | None = "water_frac"):
    """Per-chip metric of one experiment against another (seeds pooled). Points above the diagonal favour exp_y."""
    a = pooled_df[pooled_df["exp"] == exp_x].set_index("chip_id")[metric]
    b = pooled_df[pooled_df["exp"] == exp_y].set_index("chip_id")[metric]
    both = a.to_frame("x").join(b.to_frame("y"), how="inner").dropna()
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1, zorder=0)
    sizes = 24
    if size_col is not None:
        w = pooled_df[pooled_df["exp"] == exp_x].set_index("chip_id")[size_col].reindex(both.index).fillna(0)
        sizes = 16 + 220 * np.sqrt(w.to_numpy())
    ax.scatter(both["x"], both["y"], s=sizes, color=exp_color(exp_y), edgecolor="white", linewidth=1.5, alpha=0.9)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"{exp_label(exp_x)} — per-chip {metric.upper()}", fontsize=8, color=INK_2)
    ax.set_ylabel(f"{exp_label(exp_y)} — per-chip {metric.upper()}", fontsize=8, color=INK_2)
    _style(ax)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def save_fig(fig, name: str, out_dir="outputs/figures", formats: tuple[str, ...] = ("png", "pdf")) -> list:
    """Save to <out_dir>/<name>.png (300 dpi) and .pdf; returns the paths."""
    from src.utils.paths import resolve_path

    out_dir = resolve_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(path)
    return paths
