"""Daily rainfall over an event's bbox from CHIRPS, saved as a small CSV for the case-study figures.

    python -m src.gee.rainfall --event demak_2024 --start 2024-01-15 --end 2024-05-01

CHIRPS (UCSB-CHG/CHIRPS/DAILY) is a ~5 km satellite + gauge rainfall product; the
value per day is the mean over the bbox in mm. The CSV goes to docs/case_study/ so
it is versioned with the write-up and the Colab notebook can read it without
Earth Engine credentials.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.gee.export_indonesia import EVENTS_CONFIG, _ee, get_aoi, get_event, init_ee
from src.utils.paths import resolve_path

CHIRPS = "UCSB-CHG/CHIRPS/DAILY"


def chirps_daily(event: dict, start: str, end: str) -> list[dict]:
    """[{"date": "YYYY-MM-DD", "rain_mm": float}] for each day in [start, end)."""
    ee = _ee()
    aoi = get_aoi(event)
    coll = ee.ImageCollection(CHIRPS).filterDate(start, end).filterBounds(aoi)
    feats = coll.map(lambda im: ee.Feature(None, {
        "date": im.date().format("YYYY-MM-dd"),
        "rain_mm": im.reduceRegion(ee.Reducer.mean(), aoi, 5000).get("precipitation"),
    }))
    rows = [f["properties"] for f in ee.FeatureCollection(feats).getInfo()["features"]]
    return sorted(({"date": r["date"], "rain_mm": round(float(r["rain_mm"] or 0.0), 2)} for r in rows),
                  key=lambda r: r["date"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Save daily CHIRPS rainfall over an event bbox as CSV.")
    parser.add_argument("--event", required=True)
    parser.add_argument("--start", required=True, help="YYYY-MM-DD (inclusive)")
    parser.add_argument("--end", required=True, help="YYYY-MM-DD (exclusive)")
    parser.add_argument("--config", default=EVENTS_CONFIG)
    parser.add_argument("--project", default=None)
    parser.add_argument("--out", default=None, help="default docs/case_study/<event>_rainfall.csv")
    args = parser.parse_args()

    event = get_event(args.event, args.config)
    init_ee(args.project)
    rows = chirps_daily(event, args.start, args.end)
    out = resolve_path(args.out or f"docs/case_study/{args.event}_rainfall.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "rain_mm"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} days, {sum(r['rain_mm'] for r in rows):.0f} mm total -> {Path(out)}")


if __name__ == "__main__":
    main()
