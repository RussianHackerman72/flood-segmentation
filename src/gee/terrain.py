"""Static landscape features for flood susceptibility, on a 30 m grid aligned with the event's scenes.

    python -m src.gee.terrain --event demak_2024 --dry-run
    python -m src.gee.terrain --event demak_2024          # -> Drive: <drive_folder>/<event>_terrain30m.tif

The grid is the event's 10 m grid coarsened 3x (same top-left corner), so every
30 m cell covers exactly 3x3 of the 10 m mask pixels. Bands, in order (TERRAIN_BANDS):

    elev        Copernicus GLO-30 DEM (2024 release), m
    slope       degrees, from the DEM
    hand        MERIT Hydro height above nearest drainage, m
    upa         MERIT Hydro upstream drainage area, km2
    occurrence  JRC GSW 1984-2021 water occurrence, 0-100 (0 where never water)
    wc_<code>   ESA WorldCover 2021 share of the cell in each class (0-1)

Nothing here depends on the flood dates, so the features can be used to predict
where water goes before an event.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.gee.export_indonesia import METERS_PER_DEGREE, get_aoi, get_event, init_ee

SCALE_M = 30
FACTOR = 3   # 30 m / 10 m
WORLDCOVER = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water",
              90: "wetland", 95: "mangrove"}
TERRAIN_BANDS = ["elev", "slope", "hand", "upa", "occurrence"] + [f"wc_{c}" for c in WORLDCOVER]
REPO = Path(__file__).resolve().parents[2]


def grid30(bbox) -> list[float]:
    """crsTransform of the 30 m grid: the 10 m event grid with 3x larger cells, same origin."""
    deg = SCALE_M / METERS_PER_DEGREE
    return [deg, 0.0, float(bbox[0]), 0.0, -deg, float(bbox[3])]


def terrain_image(aoi, crs: str, transform: list[float]):
    import ee

    dem_coll = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").filterBounds(aoi)
    elev = dem_coll.mosaic().setDefaultProjection(dem_coll.first().projection()).rename("elev")
    slope = ee.Terrain.slope(elev).rename("slope")
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    hand = merit.select("hnd").rename("hand")
    upa = merit.select("upa").rename("upa")
    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).rename("occurrence")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    shares = [
        wc.eq(code).rename(f"wc_{code}").reduceResolution(ee.Reducer.mean(), maxPixels=1024)
        .reproject(crs=crs, crsTransform=transform)
        for code in WORLDCOVER
    ]
    continuous = [b.resample("bilinear") for b in (elev, slope, hand, upa)] + [occ]
    return ee.Image.cat(continuous + shares).select(TERRAIN_BANDS).toFloat()


def export_terrain(event: dict, dry_run: bool = False) -> dict:
    import ee

    aoi = get_aoi(event)
    crs = "EPSG:4326"
    transform = grid30(event["bbox"])
    name = f"{event['name']}_terrain30m"
    info = {"event": event["name"], "file": f"{name}.tif", "bands": TERRAIN_BANDS, "crs": crs,
            "crs_transform": transform, "scale_m": SCALE_M, "factor_vs_10m": FACTOR,
            "drive_folder": event["drive_folder"],
            "sources": {"elev": "COPERNICUS/DEM/GLO30_2024_1", "hand,upa": "MERIT/Hydro/v1_0_1",
                        "occurrence": "JRC/GSW1_4/GlobalSurfaceWater", "wc_*": "ESA/WorldCover/v200"}}
    if not dry_run:
        task = ee.batch.Export.image.toDrive(
            image=terrain_image(aoi, crs, transform), description=name, folder=event["drive_folder"],
            fileNamePrefix=name, region=aoi, crs=crs, crsTransform=transform, maxPixels=1e10, fileFormat="GeoTIFF")
        task.start()
        info["task_id"] = task.id
    return info


def fetch_terrain(event: dict, out_path) -> Path:
    """Download the feature stack straight to a local GeoTIFF (no Drive)."""
    from src.gee.export_indonesia import fetch_to_geotiff, grid_shape

    t = grid30(event["bbox"])
    return fetch_to_geotiff(terrain_image(get_aoi(event), "EPSG:4326", t), out_path, t,
                            grid_shape(event["bbox"], SCALE_M), tile=600, descriptions=TERRAIN_BANDS)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export static susceptibility features for an event.")
    ap.add_argument("--event", required=True)
    ap.add_argument("--project", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fetch", metavar="OUT_TIF", default=None,
                    help="download directly to this local GeoTIFF instead of exporting to Drive")
    args = ap.parse_args()
    event = get_event(args.event)
    init_ee(args.project)
    if args.fetch:
        print("wrote", fetch_terrain(event, args.fetch))
        return
    info = export_terrain(event, args.dry_run)
    out = REPO / "docs" / "case_study" / f"{args.event}_terrain_manifest.json"
    if not args.dry_run:
        out.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
