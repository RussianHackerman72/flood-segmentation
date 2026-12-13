"""Predict water on a GeoTIFF of any size: tile -> model -> stitch -> georeferenced mask.

    python -m src.predict --run outputs/e1_unet_s1_s42 --s1 data/indonesia/demak_2024/demak_2024_during_s1.tif
    python -m src.predict --run outputs/e1_unet_s1_s42 outputs/e1_unet_s1_s0 outputs/e1_unet_s1_s1 \
        --s1 data/indonesia/demak_2024/demak_2024_during_s1.tif \
        --before-mask outputs/indonesia/demak_2024/demak_2024_before_s1_e1_unet_s1_mask.tif \
        --permanent data/indonesia/demak_2024/demak_2024_jrc.tif

The input goes through exactly the preprocessing used in training (clean_sar /
clean_optical, clip, the run's train-split normalization stats, invalid pixels -> 0)
and is cut into overlapping 512 px tiles. Water probabilities are averaged where
tiles overlap, so there are no seams. Several --run folders (e.g. the three seeds of
one experiment) are averaged into one seed ensemble.

Outputs, next to each other in --out-dir (default outputs/indonesia/<event folder>/):
    <input stem>_<exp>_mask.tif     uint8: 0 dry, 1 water, 255 NoData (CRS/transform of the input)
    <input stem>_<exp>_prob.tif     float32 water probability (with --save-prob)
    <input stem>_<exp>_change.tif   uint8 change classes (with --before-mask), see CHANGE_CLASSES
    <input stem>_<exp>_summary.json areas in km2 and what produced them
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.crs import CRS

from src.data.io import S1_BANDS, read_tif
from src.data.preprocess import _band_stats, clean_optical, clean_sar, normalize, select_s2_bands
from src.data.stats import load_stats
from src.evaluate import _forward_probs, load_run
from src.utils.device import amp_enabled
from src.utils.paths import resolve_path

MASK_NODATA = 255
S1_EXPORT_NODATA = -9999.0  # what src.gee.export_indonesia writes for masked S1 pixels
EARTH_RADIUS_M = 6_371_008.8  # mean Earth radius (IUGG)

# change classes written by change_classes() / flood_change_map()
CHANGE_CLASSES = {0: "dry", 1: "permanent / already water", 2: "new flood water", 3: "water receded"}


# --------------------------------------------------------------------------- tiling


def _starts(n: int, tile: int, step: int) -> list[int]:
    """Tile start positions along one axis; the last tile is flush with the edge."""
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile, step))
    starts.append(n - tile)
    return starts


def tile_offsets(shape: tuple[int, int], tile: int = 512, overlap: int = 64) -> list[tuple[int, int]]:
    """(row, col) of every tile's top-left corner covering an [H, W] grid."""
    if not 0 <= overlap < tile:
        raise ValueError(f"overlap must be in [0, tile), got overlap={overlap}, tile={tile}")
    h, w = shape
    step = tile - overlap
    return [(r, c) for r in _starts(h, tile, step) for c in _starts(w, tile, step)]


def _pad_to_tile(arr: np.ndarray, tile: int) -> np.ndarray:
    """Zero-pad [C, H, W] at the bottom/right up to at least tile x tile (0 = channel mean after normalization)."""
    _, h, w = arr.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        arr = np.pad(arr, ((0, 0), (0, ph), (0, pw)))
    return arr


def tile_raster(arr: np.ndarray, tile: int = 512, overlap: int = 64) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Cut a [C, H, W] array into overlapping [C, tile, tile] tiles (padded if the raster is smaller than a tile)."""
    offsets = tile_offsets(arr.shape[1:], tile, overlap)
    padded = _pad_to_tile(arr, tile)
    tiles = [padded[:, r:r + tile, c:c + tile] for r, c in offsets]
    return tiles, offsets


class _Stitcher:
    """Running sum + count of tile predictions, averaged where tiles overlap."""

    def __init__(self, shape: tuple[int, int], tile: int):
        self.shape = shape
        ph, pw = max(shape[0], tile), max(shape[1], tile)
        self.total = np.zeros((ph, pw), dtype=np.float64)
        self.count = np.zeros((ph, pw), dtype=np.uint16)

    def add(self, pred: np.ndarray, offset: tuple[int, int]) -> None:
        r, c = offset
        th, tw = pred.shape
        self.total[r:r + th, c:c + tw] += pred
        self.count[r:r + th, c:c + tw] += 1

    def result(self) -> np.ndarray:
        h, w = self.shape
        if (self.count[:h, :w] == 0).any():
            raise RuntimeError("some pixels were not covered by any tile")
        return (self.total[:h, :w] / self.count[:h, :w]).astype(np.float32)


def stitch_tiles(preds: list[np.ndarray], offsets: list[tuple[int, int]], shape: tuple[int, int],
                 tile: int = 512, overlap: int | None = None) -> np.ndarray:
    """Reassemble [tile, tile] predictions into an [H, W] array, averaging overlaps.

    `overlap` is accepted for symmetry with tile_raster; the offsets already encode it.
    """
    if len(preds) != len(offsets):
        raise ValueError(f"{len(preds)} predictions but {len(offsets)} offsets")
    st = _Stitcher(shape, tile)
    for p, off in zip(preds, offsets):
        st.add(np.asarray(p, dtype=np.float64), off)
    return st.result()


# --------------------------------------------------------------------------- inputs


def _read_s1(path) -> tuple[np.ndarray, dict]:
    """S1 GeoTIFF [2, H, W] in dB with every NoData convention turned into NaN."""
    arr, profile = read_tif(path)
    if arr.shape[0] != len(S1_BANDS):
        raise ValueError(f"{path}: expected {len(S1_BANDS)} S1 bands (VV, VH), got {arr.shape[0]}")
    nd = profile.get("nodata")
    if nd is not None and np.isfinite(nd):
        arr[arr == nd] = np.nan
    arr[arr <= S1_EXPORT_NODATA] = np.nan
    return arr, profile


def load_inputs(cfg: dict, s1_path=None, s2_path=None) -> tuple[np.ndarray, np.ndarray, dict]:
    """(model input [C, H, W] float32, NoData mask [H, W] bool, rasterio profile) for a run's input mode.

    Same steps as Sen1Floods11Dataset.load_image. A pixel is NoData if any band of any
    input it uses is invalid; the S1 and S2 rasters must share one grid.
    """
    data = cfg["data"]
    inputs = data["inputs"]
    stats = load_stats(resolve_path(data["stats"]))
    sar_clip = tuple(data["sar_clip"]) if data.get("sar_clip") is not None else None
    s2_clip = tuple(data["s2_clip"]) if data.get("s2_clip") is not None else None
    s2_bands = list(data.get("s2_bands") or ["B2", "B3", "B4", "B8"])

    parts, invalid, profile = [], None, None
    if inputs in ("s1", "s1s2"):
        if s1_path is None:
            raise ValueError(f"this run uses inputs={inputs!r}: pass an S1 GeoTIFF (--s1)")
        raw, profile = _read_s1(s1_path)
        x, inv = clean_sar(raw, sar_clip)
        mean, std = _band_stats(stats["s1"], S1_BANDS)
        x = normalize(x, mean, std)
        x[inv] = 0.0
        parts.append(x)
        invalid = inv.any(axis=0)
    if inputs in ("s2", "s1s2"):
        if s2_path is None:
            raise ValueError(f"this run uses inputs={inputs!r}: pass an S2 GeoTIFF (--s2)")
        raw, p2 = read_tif(s2_path)
        if profile is not None:
            _check_same_grid(profile, p2, s1_path, s2_path)
        profile = profile or p2
        x, inv = clean_optical(select_s2_bands(raw, s2_bands), clip=s2_clip)
        mean, std = _band_stats(stats["s2"], s2_bands)
        x = normalize(x, mean, std)
        x[inv] = 0.0
        parts.append(x)
        invalid = inv.any(axis=0) if invalid is None else invalid | inv.any(axis=0)
    return np.concatenate(parts, axis=0).astype(np.float32), invalid, profile


def _check_same_grid(p1: dict, p2: dict, path1, path2) -> None:
    same = (p1["width"], p1["height"]) == (p2["width"], p2["height"]) and p1["crs"] == p2["crs"] and \
        np.allclose(tuple(p1["transform"])[:6], tuple(p2["transform"])[:6], rtol=0, atol=1e-9)
    if not same:
        raise ValueError(f"{path1} and {path2} are not on the same pixel grid; export both with the same "
                         "crsTransform (src.gee.export_indonesia does this) or resample one onto the other")


# --------------------------------------------------------------------------- prediction


@torch.no_grad()
def predict_array(models, image: np.ndarray, device: torch.device, tile: int = 512, overlap: int = 64,
                  batch_size: int = 4, tta: bool = False, use_amp: bool = False) -> np.ndarray:
    """Water probability [H, W] for a preprocessed [C, H, W] image, averaged over `models` (one or several)."""
    models = models if isinstance(models, (list, tuple)) else [models]
    shape = image.shape[1:]
    offsets = tile_offsets(shape, tile, overlap)
    padded = _pad_to_tile(image, tile)
    st = _Stitcher(shape, tile)
    for i in range(0, len(offsets), batch_size):
        batch_offs = offsets[i:i + batch_size]
        x = torch.from_numpy(np.stack([padded[:, r:r + tile, c:c + tile] for r, c in batch_offs])).to(device)
        probs = sum(_forward_probs(m, x, tta, use_amp, device) for m in models) / len(models)
        for p, off in zip(probs.cpu().numpy(), batch_offs):
            st.add(p, off)
    return st.result()


def load_runs(run_dirs, device=None):
    """Models + the shared config of one or more runs; they must agree on inputs, bands and stats."""
    run_dirs = [run_dirs] if isinstance(run_dirs, (str, Path)) else list(run_dirs)
    models, cfgs = [], []
    for rd in run_dirs:
        model, cfg, dev, _ = load_run(rd, device=device)
        models.append(model)
        cfgs.append(cfg)
        device = dev
    keys = lambda c: (c["data"]["inputs"], tuple(c["data"].get("s2_bands") or []), c["data"]["stats"])  # noqa: E731
    if len({keys(c) for c in cfgs}) > 1:
        raise ValueError("runs disagree on inputs / s2_bands / stats, so they can't be ensembled")
    return models, cfgs[0], device


def write_mask(path, mask: np.ndarray, profile: dict, dtype="uint8", nodata=MASK_NODATA) -> Path:
    """Single-band GeoTIFF with the input's CRS and transform."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: profile[k] for k in ("crs", "transform", "width", "height")}
    out.update(driver="GTiff", count=1, dtype=dtype, nodata=nodata, compress="deflate")
    if mask.shape[0] >= 256 and mask.shape[1] >= 256:
        out.update(tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **out) as dst:
        dst.write(mask.astype(dtype), 1)
    return path


def predict_geotiff(run_dir, out_path, s1_path=None, s2_path=None, threshold: float = 0.5, tile: int = 512,
                    overlap: int = 64, batch_size: int = 4, tta: bool = False, prob_path=None,
                    device=None, loaded=None) -> dict:
    """Predict a water mask for one scene and write it as a GeoTIFF; returns a summary dict.

    `run_dir` may be one run folder or a list (seed ensemble). `loaded` = load_runs(...)
    output, to avoid reloading the models for every scene.
    """
    models, cfg, device = loaded or load_runs(run_dir, device)
    image, invalid, profile = load_inputs(cfg, s1_path, s2_path)
    use_amp = amp_enabled(device, cfg["train"].get("amp", "auto"))
    prob = predict_array(models, image, device, tile, overlap, batch_size, tta, use_amp)
    mask = (prob > threshold).astype(np.uint8)
    mask[invalid] = MASK_NODATA
    write_mask(out_path, mask, profile)
    if prob_path is not None:
        prob = prob.copy()
        prob[invalid] = np.nan
        write_mask(prob_path, prob, profile, dtype="float32", nodata=np.nan)

    transform, crs = profile["transform"], profile["crs"]
    return {
        "mask": str(out_path), "prob": str(prob_path) if prob_path else None,
        "exp": cfg["name"], "inputs": cfg["data"]["inputs"], "n_models": len(models),
        "threshold": threshold, "tta": tta, "tile": tile, "overlap": overlap,
        "s1": str(s1_path) if s1_path else None, "s2": str(s2_path) if s2_path else None,
        "shape": list(mask.shape), "crs": str(crs),
        "nodata_frac": float(invalid.mean()),
        "valid_area_km2": area_km2(mask != MASK_NODATA, transform, crs),
        "water_area_km2": water_area_km2(mask, transform, crs),
    }


# --------------------------------------------------------------------------- areas


def pixel_area_m2(transform, crs=None, height: int | None = None) -> np.ndarray | float:
    """Area of one pixel in m2: a float for a projected CRS, or a per-row [H] array for a geographic one.

    In degrees (e.g. EPSG:4326) a pixel shrinks towards the poles, so each row's area is
    the exact spherical cell area R^2 * dlon * |sin(lat_top) - sin(lat_bottom)|.
    A CRS of None is treated as projected in metres.
    """
    a, b, _, d, e, f = tuple(transform)[:6]
    if b != 0 or d != 0:
        raise ValueError("rotated/sheared transforms are not supported")
    crs = CRS.from_user_input(crs) if crs is not None else None
    if crs is None or not crs.is_geographic:
        return abs(a * e)
    if height is None:
        raise ValueError("height is needed for a geographic CRS")
    lat_edges = np.radians(f + e * np.arange(height + 1))
    return EARTH_RADIUS_M ** 2 * abs(np.radians(a)) * np.abs(np.diff(np.sin(lat_edges)))


def area_km2(selected: np.ndarray, transform, crs=None) -> float:
    """Area of the True pixels of a boolean [H, W] array, in km2."""
    selected = np.asarray(selected, dtype=bool)
    px = pixel_area_m2(transform, crs, selected.shape[0])
    if np.isscalar(px):
        return float(selected.sum() * px / 1e6)
    return float((selected.sum(axis=1) * px).sum() / 1e6)


def water_area_km2(mask: np.ndarray, transform, crs=None) -> float:
    """Area of water pixels (mask == 1; NoData 255 is not counted)."""
    return area_km2(np.asarray(mask) == 1, transform, crs)


def change_classes(before: np.ndarray, during: np.ndarray, permanent: np.ndarray | None = None) -> np.ndarray:
    """Per-pixel change map (uint8, see CHANGE_CLASSES; 255 = NoData in either date).

    New flood water = water during, dry before, and not JRC permanent water.
    Water in both dates, or JRC permanent water that is wet during, is class 1.
    """
    before, during = np.asarray(before), np.asarray(during)
    if before.shape != during.shape:
        raise ValueError(f"before {before.shape} and during {during.shape} masks differ in shape")
    out = np.zeros(during.shape, dtype=np.uint8)
    wet_b, wet_d = before == 1, during == 1
    perm = np.zeros_like(wet_d) if permanent is None else (np.asarray(permanent) == 1)
    if perm.shape != during.shape:
        raise ValueError(f"permanent water {perm.shape} and masks {during.shape} differ in shape")
    out[wet_d & (wet_b | perm)] = 1
    out[wet_d & ~wet_b & ~perm] = 2
    out[wet_b & ~wet_d] = 3
    out[(before == MASK_NODATA) | (during == MASK_NODATA)] = MASK_NODATA
    return out


def flooded_area_km2(during: np.ndarray, before: np.ndarray, transform, crs=None,
                     permanent: np.ndarray | None = None) -> float:
    """Area of new flood water: wet during, dry before, not permanent water, valid in both dates."""
    return area_km2(change_classes(before, during, permanent) == 2, transform, crs)


def _read_mask(path) -> tuple[np.ndarray, dict]:
    arr, profile = read_tif(path, dtype=None)
    return arr[0], profile


# --------------------------------------------------------------------------- CLI


def default_out_dir(input_path: Path) -> Path:
    """outputs/indonesia/<parent folder of the input>, e.g. outputs/indonesia/demak_2024."""
    return resolve_path("outputs/indonesia") / Path(input_path).parent.name


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiled water prediction on a GeoTIFF scene.")
    parser.add_argument("--run", nargs="+", required=True, help="run folder(s); several = seed ensemble")
    parser.add_argument("--s1", default=None, help="S1 GeoTIFF (VV, VH in dB)")
    parser.add_argument("--s2", default=None, help="S2 GeoTIFF (13 bands), same grid as --s1")
    parser.add_argument("--out-dir", default=None, help="default: outputs/indonesia/<input's folder name>")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tta", action="store_true", help="average over flips")
    parser.add_argument("--save-prob", action="store_true", help="also write the probability raster")
    parser.add_argument("--before-mask", default=None, help="mask of the pre-flood date, for the change map")
    parser.add_argument("--permanent", default=None, help="JRC permanent-water GeoTIFF on the same grid")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    main_input = Path(args.s1 or args.s2 or parser.error("pass --s1 and/or --s2"))
    loaded = load_runs(args.run, args.device)
    exp = loaded[1]["name"]
    out_dir = resolve_path(args.out_dir) if args.out_dir else default_out_dir(main_input)
    stem = f"{main_input.stem}_{exp}"
    summary = predict_geotiff(
        args.run, out_dir / f"{stem}_mask.tif", args.s1, args.s2, args.threshold, args.tile, args.overlap,
        args.batch_size, args.tta, out_dir / f"{stem}_prob.tif" if args.save_prob else None, loaded=loaded,
    )
    summary["runs"] = [str(r) for r in args.run]
    print(f"{stem}: water {summary['water_area_km2']:.2f} km2 of {summary['valid_area_km2']:.2f} km2 valid "
          f"({summary['nodata_frac']:.1%} NoData) -> {summary['mask']}")

    if args.before_mask:
        during, profile = _read_mask(summary["mask"])
        before, p_before = _read_mask(args.before_mask)
        _check_same_grid(profile, p_before, summary["mask"], args.before_mask)
        permanent = None
        if args.permanent:
            permanent, p_perm = _read_mask(args.permanent)
            _check_same_grid(profile, p_perm, summary["mask"], args.permanent)
        change = change_classes(before, during, permanent)
        write_mask(out_dir / f"{stem}_change.tif", change, profile)
        t, crs = profile["transform"], profile["crs"]
        summary.update({
            "before_mask": args.before_mask, "permanent": args.permanent, "change": str(out_dir / f"{stem}_change.tif"),
            "flooded_area_km2": area_km2(change == 2, t, crs),
            "persistent_water_km2": area_km2(change == 1, t, crs),
            "receded_area_km2": area_km2(change == 3, t, crs),
        })
        print(f"new flood water {summary['flooded_area_km2']:.2f} km2 | already water "
              f"{summary['persistent_water_km2']:.2f} km2 | receded {summary['receded_area_km2']:.2f} km2")

    (out_dir / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
