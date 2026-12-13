"""Export Sentinel-1 (and optionally Sentinel-2 + JRC permanent water) for an Indonesian flood event.

    python -m src.gee.export_indonesia --event demak_2024 --list
    python -m src.gee.export_indonesia --event demak_2024 --s2 --jrc
    python -m src.gee.export_indonesia --event demak_2024 --phases during during2 --dry-run

Each event lists its date windows (phases) under `windows:` in the config, in
time order: typically before / during / after, plus any extra named passes such as
`receding` or a second flood wave (`before2`, `during2`). Window dates are UTC,
which is what Earth Engine filters on.

Run --list first: it prints every S1 acquisition in each date window with its
orbit, relative orbit and how much of the AOI it covers, so you can check the dates
and pin `relative_orbit` in configs/indonesia_events.yaml before exporting.

The exports match Sen1Floods11's S1Hand chips: COPERNICUS/S1_GRD (already
calibrated, terrain-corrected and in dB), IW mode, VV + VH, 10 m, EPSG:4326.
Every image of one event is exported on the same pixel grid (an explicit
crsTransform built from the bbox), so before/during masks and S1/S2 stacks line
up pixel for pixel. Files land in Google Drive under `drive_folder`; download
them into data/indonesia/<event>/ and run src.predict on them.

The Earth Engine project id comes from --project or the EE_PROJECT environment
variable. The first run opens a browser to authenticate.

Output names (one GeoTIFF each):
    <event>_<phase>_s1.tif        float32, 2 bands VV, VH in dB; NoData = -9999
    <event>_<phase>_s2.tif        int16, 13 bands B1..B12 incl. B8A (L1C TOA x 10000); NoData = 0
    <event>_<phase>_s2cloud.tif   uint8, s2cloudless cloud probability 0-100
    <event>_jrc.tif               uint8, 1 = permanent water (JRC GSW seasonality = 12 months)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
from pathlib import Path

import yaml

from src.data.io import S2_BANDS
from src.utils.paths import resolve_path

EVENTS_CONFIG = "configs/indonesia_events.yaml"
PHASE_NAME = re.compile(r"^[a-z][a-z0-9]*$")  # goes into file names, so keep it simple
S1_COLLECTION = "COPERNICUS/S1_GRD"
S2_COLLECTION = "COPERNICUS/S2_HARMONIZED"  # L1C TOA like Sen1Floods11, with the 2022 +1000 offset removed
S2_CLOUD_COLLECTION = "COPERNICUS/S2_CLOUD_PROBABILITY"
JRC_IMAGE = "JRC/GSW1_4/GlobalSurfaceWater"
S1_NODATA = -9999.0
MIN_S2_COVERAGE = 0.5   # optical scenes covering less of the AOI than this are not worth exporting
METERS_PER_DEGREE = 111_320.0  # at the equator; Indonesia sits within ~11 degrees of it


# --------------------------------------------------------------------------- config (no Earth Engine needed)


def load_events(path: str | Path = EVENTS_CONFIG) -> dict[str, dict]:
    """{event name: event dict with the file's defaults filled in}."""
    with open(resolve_path(path), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    defaults = raw.get("defaults", {})
    events = {}
    for name, ev in (raw.get("events") or {}).items():
        ev = {**defaults, **ev, "name": name}
        validate_event(ev)
        events[name] = ev
    return events


def get_event(name: str, path: str | Path = EVENTS_CONFIG) -> dict:
    events = load_events(path)
    if name not in events:
        raise KeyError(f"unknown event {name!r}; known: {sorted(events)}")
    return events[name]


def _date(value) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def validate_event(ev: dict) -> None:
    """Fail early on a malformed event instead of inside an Earth Engine call."""
    name = ev.get("name", "?")
    bbox = ev.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        raise ValueError(f"{name}: bbox must be [lon_min, lat_min, lon_max, lat_max]")
    lon_min, lat_min, lon_max, lat_max = bbox
    if not (-180 <= lon_min < lon_max <= 180 and -90 <= lat_min < lat_max <= 90):
        raise ValueError(f"{name}: bbox {bbox} is not ordered [lon_min, lat_min, lon_max, lat_max]")
    if ev.get("orbit") not in ("ASCENDING", "DESCENDING"):
        raise ValueError(f"{name}: orbit must be ASCENDING or DESCENDING, got {ev.get('orbit')!r}")
    windows = ev.get("windows")
    if not isinstance(windows, dict) or not windows:
        raise ValueError(f"{name}: needs a non-empty `windows:` mapping of phase -> {{start, end, target}}")
    for phase in windows:
        if not PHASE_NAME.match(str(phase)):
            raise ValueError(f"{name}: phase name {phase!r} must be lowercase letters/digits, starting with a letter")
        start, end, target = phase_window(ev, phase)
        if not start < end:
            raise ValueError(f"{name}.{phase}: start {start} must be before end {end}")
        if not start <= target < end:
            raise ValueError(f"{name}.{phase}: target {target} is outside [{start}, {end})")


def event_phases(ev: dict) -> list[str]:
    """Phase names of an event, in the order the config lists them."""
    return list(ev.get("windows") or {})


def phase_window(ev: dict, phase: str) -> tuple[dt.date, dt.date, dt.date]:
    """(start, end, target) dates of one phase; end is exclusive, target defaults to the window middle."""
    windows = ev.get("windows") or {}
    if phase not in windows:
        raise KeyError(f"event {ev.get('name')!r} has no {phase!r} window; it has {list(windows)}")
    w = windows[phase]
    start, end = _date(w["start"]), _date(w["end"])
    target = _date(w["target"]) if w.get("target") is not None else start + (end - start) / 2
    return start, end, target


def grid_transform(bbox, scale_m: float = 10.0, crs: str = "EPSG:4326") -> list[float] | None:
    """Affine [xScale, xShear, xOrigin, yShear, yScale, yOrigin] anchored at the bbox's top-left corner.

    Passing the same crsTransform to every export of an event puts all of them on one
    pixel grid. Only built for EPSG:4326 (degrees); for a projected CRS return None and
    let Earth Engine use `scale`.
    """
    if crs.upper() != "EPSG:4326":
        return None
    deg = scale_m / METERS_PER_DEGREE
    lon_min, _, _, lat_max = bbox
    return [deg, 0.0, float(lon_min), 0.0, -deg, float(lat_max)]


def output_name(event: str, phase: str | None, kind: str) -> str:
    return f"{event}_{phase}_{kind}" if phase else f"{event}_{kind}"


# --------------------------------------------------------------------------- Earth Engine


def _ee():
    try:
        import ee
    except ImportError as e:  # pragma: no cover - depends on the optional install
        raise ImportError("earthengine-api is not installed: pip install -r requirements-optional.txt") from e
    return ee


def init_ee(project: str | None = None):
    """Initialise Earth Engine, authenticating in the browser the first time."""
    ee = _ee()
    project = project or os.environ.get("EE_PROJECT")
    if not project:
        raise ValueError("no Earth Engine project: pass --project or set EE_PROJECT")
    try:
        ee.Initialize(project=project)
    except Exception:  # noqa: BLE001 - ee raises a generic EEException when credentials are missing
        ee.Authenticate()
        ee.Initialize(project=project)
    return ee


def get_aoi(event: dict):
    ee = _ee()
    return ee.Geometry.Rectangle(list(event["bbox"]), proj="EPSG:4326", geodesic=False)


def s1_collection(aoi, start, end, orbit: str, relative_orbit: int | None = None):
    """S1 GRD IW scenes with both VV and VH over the AOI, one orbit direction."""
    ee = _ee()
    coll = (
        ee.ImageCollection(S1_COLLECTION)
        .filterBounds(aoi)
        .filterDate(str(start), str(end))
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit))
    )
    if relative_orbit is not None:
        coll = coll.filter(ee.Filter.eq("relativeOrbitNumber_start", int(relative_orbit)))
    return coll


def s2_collection(aoi, start, end, max_cloud: float = 60):
    """S2 L1C (harmonized) scenes over the AOI below a scene-level cloud percentage."""
    ee = _ee()
    return (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(aoi)
        .filterDate(str(start), str(end))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
    )


def pick_image(coll, target_date, aoi=None):
    """Mosaic of the pass closest to target_date.

    One satellite pass is split into several slices (S1) or granules (S2) taken within
    seconds of each other, so everything within an hour of the closest acquisition is
    mosaicked. With `aoi`, the closest pass is chosen among those touching it.
    Raises if the collection is empty.
    """
    ee = _ee()
    if coll.size().getInfo() == 0:
        raise RuntimeError("no images in this window; widen the dates or check orbit/relative_orbit with --list")
    target = ee.Date(str(target_date))
    with_diff = coll.map(lambda im: im.set("date_diff", im.date().difference(target, "second").abs()))
    first = ee.Image(with_diff.sort("date_diff").first())
    t0 = first.date()
    same_pass = coll.filterDate(t0.advance(-1, "hour"), t0.advance(1, "hour"))
    mosaic = same_pass.mosaic()
    if aoi is not None:  # a mosaic has no footprint of its own, so measure the union of its parts
        mosaic = mosaic.set("coverage", same_pass.geometry().intersection(aoi, 1).area(1).divide(aoi.area(1)))
    # copyProperties skips any property the sensor doesn't have (S1 has no cloud %, S2 no orbit number)
    mosaic = ee.Image(mosaic.copyProperties(
        first, ["system:time_start", "relativeOrbitNumber_start", "platform_number", "CLOUDY_PIXEL_PERCENTAGE"]))
    return mosaic.set("acq_time", t0.format("YYYY-MM-dd'T'HH:mm")).set("n_parts", same_pass.size())


def prepare_s1(img):
    """VV, VH float32 in dB, masked pixels written as S1_NODATA."""
    return img.select(["VV", "VH"]).toFloat().unmask(S1_NODATA, False)


def prepare_s2(img):
    """13 bands in Sen1Floods11 order as int16, masked pixels written as 0."""
    return img.select(S2_BANDS).toInt16().unmask(0, False)


def s2_cloud_probability(aoi, s2_img):
    """s2cloudless probability (0-100) for the same pass as s2_img."""
    ee = _ee()
    t0 = ee.Date(s2_img.get("system:time_start"))
    probs = ee.ImageCollection(S2_CLOUD_COLLECTION).filterBounds(aoi).filterDate(
        t0.advance(-1, "hour"), t0.advance(1, "hour"))
    return probs.mosaic().select("probability").toUint8().unmask(0, False)


def cloud_fraction(aoi, cloud_prob, threshold: int = 50) -> float | None:
    """Share of the AOI with cloud probability above threshold (coarse, 60 m)."""
    stats = cloud_prob.gt(threshold).reduceRegion(
        reducer=_ee().Reducer.mean(), geometry=aoi, scale=60, maxPixels=1e9, bestEffort=True)
    return stats.get("probability").getInfo()


def jrc_permanent_water(aoi=None):
    """1 where JRC Global Surface Water saw water in all 12 months of the year (seasonality == 12)."""
    ee = _ee()
    return ee.Image(JRC_IMAGE).select("seasonality").gte(12).unmask(0, False).toUint8().rename("permanent_water")


def export_to_drive(img, name: str, aoi, folder: str, scale: float = 10, crs: str = "EPSG:4326",
                    crs_transform: list[float] | None = None, start: bool = True):
    """Start a GeoTIFF export to Google Drive; returns the ee task."""
    ee = _ee()
    kwargs = dict(
        image=img, description=name, folder=folder, fileNamePrefix=name, region=aoi,
        crs=crs, maxPixels=1e10, fileFormat="GeoTIFF",
    )
    if crs_transform is not None:
        kwargs["crsTransform"] = crs_transform
    else:
        kwargs["scale"] = scale
    task = ee.batch.Export.image.toDrive(**kwargs)
    if start:
        task.start()
    return task


def grid_shape(bbox, scale_m: float = 10.0) -> tuple[int, int]:
    """(height, width) in pixels of the event grid that grid_transform anchors at the bbox corner.

    Rounded up, as Earth Engine does when it clips an export to the region (Demak's
    0.45 deg box -> 5010 px at 10 m, 1670 at 30 m: the 30 m grid is exactly 3x coarser).
    """
    import math
    deg = scale_m / METERS_PER_DEGREE
    return (math.ceil((bbox[3] - bbox[1]) / deg - 1e-6), math.ceil((bbox[2] - bbox[0]) / deg - 1e-6))


def fetch_to_geotiff(img, out_path, transform: list[float], shape: tuple[int, int], tile: int = 1024,
                     nodata=None, crs: str = "EPSG:4326", descriptions=None) -> Path:
    """Download an ee.Image on an exact grid to a local GeoTIFF via computePixels, tile by tile.

    The same grid as export_to_drive with crsTransform, so local and Drive files are
    interchangeable. Each request stays under the 48 MB computePixels limit.
    """
    import numpy as np
    import rasterio
    from rasterio.transform import Affine

    ee = _ee()
    bands = img.bandNames().getInfo()
    h, w = shape
    out = None
    for r in range(0, h, tile):
        for c in range(0, w, tile):
            th, tw = min(tile, h - r), min(tile, w - c)
            arr = ee.data.computePixels({
                "expression": img, "fileFormat": "NUMPY_NDARRAY",
                "grid": {"dimensions": {"width": tw, "height": th}, "crsCode": crs,
                         "affineTransform": {"scaleX": transform[0], "shearX": 0,
                                             "translateX": transform[2] + c * transform[0], "shearY": 0,
                                             "scaleY": transform[4], "translateY": transform[5] + r * transform[4]}},
            })
            if out is None:
                out = np.zeros((len(bands), h, w), arr.dtype[0])
            for i, b in enumerate(bands):
                out[i, r:r + th, c:c + tw] = arr[b]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(driver="GTiff", width=w, height=h, count=len(bands), dtype=out.dtype.name, crs=crs,
                transform=Affine(transform[0], 0, transform[2], 0, transform[4], transform[5]),
                compress="deflate", tiled=True, blockxsize=256, blockysize=256, nodata=nodata)
    with rasterio.open(out_path, "w", **prof) as dst:
        dst.write(out)
        dst.descriptions = tuple(descriptions or bands)
    return out_path


def coverage_fraction(img, aoi):
    """Share of the AOI inside the image footprint (server-side ee.Number)."""
    return img.geometry().intersection(aoi, 1).area(1).divide(aoi.area(1))


def list_acquisitions(event: dict, phases=None, use_relative_orbit: bool = False) -> list[dict]:
    """Every S1 scene in each phase window with date, orbit and AOI coverage (client-side list)."""
    ee = _ee()
    aoi = get_aoi(event)
    rows = []
    for phase in phases or event_phases(event):
        start, end, _ = phase_window(event, phase)
        rel = event.get("relative_orbit") if use_relative_orbit else None
        coll = s1_collection(aoi, start, end, event["orbit"], rel)
        feats = coll.map(lambda im: ee.Feature(None, {
            "time": im.date().format("YYYY-MM-dd'T'HH:mm"),
            "relative_orbit": im.get("relativeOrbitNumber_start"),
            "platform": im.get("platform_number"),
            "coverage": coverage_fraction(im, aoi),
        }))
        for f in ee.FeatureCollection(feats).getInfo()["features"]:
            rows.append({"phase": phase, **f["properties"]})
    return rows


def _image_info(img, keys) -> dict:
    """Image properties as a plain dict (one server round trip); missing keys come back as None."""
    got = img.toDictionary(keys).getInfo()
    return {k: got.get(k) for k in keys}


def export_event(event: dict, phases=None, with_s2: bool = False, with_jrc: bool = False,
                 dry_run: bool = False, out_dir: str | Path | None = None, only=None, local: bool = False) -> dict:
    """Queue every export for one event and write a manifest of what was chosen.

    `only`: output names (e.g. demak_2024_during2_s1) to re-queue, such as exports that
    failed; everything else is skipped and the existing manifest keeps its entries for them.
    `local`: download each image straight into out_dir (computePixels) instead of to Drive.
    """
    only = {o.removesuffix(".tif") for o in only} if only else None
    aoi = get_aoi(event)
    name, folder = event["name"], event["drive_folder"]
    scale, crs = event["scale_m"], event["crs"]
    transform = grid_transform(event["bbox"], scale, crs)
    manifest = {"event": name, "bbox": list(event["bbox"]), "crs": crs, "scale_m": scale,
                "crs_transform": transform, "orbit": event["orbit"], "drive_folder": folder,
                "created": dt.datetime.now().isoformat(timespec="seconds"), "dry_run": dry_run, "images": []}

    local_dir = resolve_path(out_dir or f"data/indonesia/{name}")
    nodata = {"s1": S1_NODATA, "s2": 0, "s2cloud": None, "jrc": None}

    def queue(img, phase, kind, info):
        fname = output_name(name, phase, kind)
        if only is not None and fname not in only:
            return
        task = None
        if not dry_run and local:
            fetch_to_geotiff(img, local_dir / f"{fname}.tif", transform, grid_shape(event["bbox"], scale),
                             nodata=nodata.get(kind))
        elif not dry_run:
            task = export_to_drive(img, fname, aoi, folder, scale, crs, transform)
        manifest["images"].append({"file": f"{fname}.tif", "phase": phase, "kind": kind,
                                   "task_id": getattr(task, "id", None), **info})
        verb = "would export" if dry_run else ("downloaded" if local else "queued")
        print(f"{verb} {fname}.tif  {info}")

    for phase in phases or event_phases(event):
        start, end, target = phase_window(event, phase)
        coll = s1_collection(aoi, start, end, event["orbit"], event.get("relative_orbit"))
        s1 = pick_image(coll, target, aoi)
        info = _image_info(s1, ["acq_time", "n_parts", "relativeOrbitNumber_start", "platform_number", "coverage"])
        if info.get("coverage") is not None and info["coverage"] < 0.95:
            print(f"warning: the {phase} S1 pass covers only {info['coverage']:.0%} of the AOI")
        queue(prepare_s1(s1), phase, "s1", info)

        if with_s2:
            try:
                s2 = pick_image(s2_collection(aoi, start, end, event.get("s2_max_cloud", 60)), target, aoi)
            except RuntimeError:
                print(f"no S2 scene under {event.get('s2_max_cloud', 60)}% cloud for {phase}; skipped")
                continue
            s2_info = _image_info(s2, ["acq_time", "n_parts", "CLOUDY_PIXEL_PERCENTAGE", "coverage"])
            if (s2_info.get("coverage") or 0) < MIN_S2_COVERAGE:
                print(f"the {phase} S2 scene covers only {s2_info.get('coverage') or 0:.0%} of the AOI; skipped")
                continue
            cloud = s2_cloud_probability(aoi, s2)
            s2_info["aoi_cloud_frac"] = cloud_fraction(aoi, cloud)
            queue(prepare_s2(s2), phase, "s2", s2_info)
            queue(cloud, phase, "s2cloud", {"acq_time": s2_info["acq_time"]})

    if with_jrc:
        queue(jrc_permanent_water(aoi), None, "jrc", {"source": JRC_IMAGE, "rule": "seasonality == 12"})

    out_dir = resolve_path(out_dir or f"data/indonesia/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("export_manifest_dryrun.json" if dry_run else "export_manifest.json")
    if only is not None:
        missing = only - {Path(i["file"]).stem for i in manifest["images"]}
        if missing:
            print(f"warning: nothing matched {sorted(missing)}; check the names against the manifest")
        if path.exists():  # merge: replace the re-queued entries, keep the rest
            old = json.loads(path.read_text(encoding="utf-8"))
            redone = {i["file"] for i in manifest["images"]}
            manifest["images"] = [i for i in old["images"] if i["file"] not in redone] + manifest["images"]
            manifest["created"] = old.get("created", manifest["created"])
            manifest["requeued"] = old.get("requeued", []) + [
                {"at": dt.datetime.now().isoformat(timespec="seconds"), "files": sorted(redone)}]
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"manifest -> {path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Sentinel-1/2 for an Indonesian flood event to Google Drive.")
    parser.add_argument("--event", required=True, help="event name in configs/indonesia_events.yaml")
    parser.add_argument("--config", default=EVENTS_CONFIG)
    parser.add_argument("--project", default=None, help="Earth Engine Cloud project id (default: $EE_PROJECT)")
    parser.add_argument("--phases", nargs="+", default=None, help="subset of the event's windows (default: all)")
    parser.add_argument("--list", action="store_true", help="only list S1 acquisitions per window, export nothing")
    parser.add_argument("--s2", action="store_true", help="also export S2 L1C + s2cloudless probability")
    parser.add_argument("--jrc", action="store_true", help="also export JRC permanent water on the same grid")
    parser.add_argument("--dry-run", action="store_true", help="pick images and write the manifest, start no tasks")
    parser.add_argument("--local", action="store_true",
                        help="download straight to data/indonesia/<event>/ instead of exporting to Drive")
    parser.add_argument("--only", nargs="+", default=None,
                        help="re-queue just these outputs (e.g. failed ones): demak_2024_during2_s1 ...")
    args = parser.parse_args()

    event = get_event(args.event, args.config)
    unknown = sorted(set(args.phases or []) - set(event_phases(event)))
    if unknown:
        parser.error(f"{args.event} has no window(s) {unknown}; it has {event_phases(event)}")
    if not event.get("verified", False):
        print(f"note: {args.event} has verified: false; check its dates and bbox against BNPB/news reports")
    init_ee(args.project)

    if args.list:
        rows = list_acquisitions(event, args.phases)
        if not rows:
            print("no S1 acquisitions in any window")
        for r in rows:
            print(f"{r['phase']:7s} {r['time']}  S1{r['platform']}  rel.orbit {r['relative_orbit']:>3}  "
                  f"AOI coverage {r['coverage']:.0%}")
        return

    export_event(event, args.phases, args.s2, args.jrc, args.dry_run, only=args.only, local=args.local)
    if not args.dry_run and not args.local:
        print("track the tasks at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
