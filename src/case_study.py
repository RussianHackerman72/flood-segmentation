"""Helpers for the Indonesia case-study notebook (notebooks/04_indonesia_case_study.ipynb).

Pure numpy/pandas on masks that src.predict writes (0 dry, 1 water, 255 NoData),
so the notebook stays a thin sequence of calls and the maths is unit-tested.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import S2_BANDS
from src.predict import MASK_NODATA, area_km2

WIB = dt.timezone(dt.timedelta(hours=7), "WIB")


def scene_path(scenes_dir, event: str, phase: str | None, kind: str) -> Path:
    """<scenes_dir>/<event>_<phase>_<kind>.tif, the names src.gee.export_indonesia writes."""
    name = f"{event}_{phase}_{kind}" if phase else f"{event}_{kind}"
    return Path(scenes_dir) / f"{name}.tif"


def load_manifest(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def event_tz(event: dict | None) -> dt.timezone:
    """The event's local time zone from its config `timezone: {name, utc_offset}` (default WIB)."""
    tz = (event or {}).get("timezone") or {}
    if not tz:
        return WIB
    return dt.timezone(dt.timedelta(hours=tz["utc_offset"]), tz.get("name"))


def acquisitions(manifest: dict, kind: str = "s1", tz: dt.timezone = WIB) -> dict[str, dt.datetime]:
    """{phase: local acquisition time} for one kind of export, from the export manifest (default WIB)."""
    out = {}
    for img in manifest["images"]:
        if img["kind"] == kind and img.get("acq_time"):
            utc = dt.datetime.fromisoformat(img["acq_time"]).replace(tzinfo=dt.timezone.utc)
            out[img["phase"]] = utc.astimezone(tz)
    return out


def water_table(masks: dict[str, np.ndarray], transform, crs, permanent: np.ndarray | None = None,
                dates: dict[str, dt.datetime] | None = None) -> pd.DataFrame:
    """One row per phase: water km2, water outside permanent water km2, NoData share."""
    rows = []
    for phase, m in masks.items():
        m = np.asarray(m)
        water = m == 1
        outside = water if permanent is None else water & (np.asarray(permanent) != 1)
        rows.append({
            "phase": phase,
            "date": dates[phase].date() if dates and phase in dates else None,
            "water_km2": area_km2(water, transform, crs),
            "water_outside_permanent_km2": area_km2(outside, transform, crs),
            "nodata_frac": float((m == MASK_NODATA).mean()),
        })
    return pd.DataFrame(rows)


def cloud_mask(cloud_prob: np.ndarray, threshold: int = 50) -> np.ndarray:
    """True where s2cloudless probability is above threshold."""
    return np.asarray(cloud_prob) > threshold


def ndwi_water(s2: np.ndarray, cloud_prob: np.ndarray | None = None, threshold: float = 0.0,
               cloud_threshold: int = 50) -> np.ndarray:
    """Model-free water reference from a 13-band S2 scene: NDWI = (B3 - B8) / (B3 + B8) > threshold.

    Returns a mask (0 dry, 1 water, 255 NoData) with clouds and S2 NoData (0) as 255.
    McFeeters' NDWI; 0 is the textbook threshold, open water is usually well above it.
    """
    if s2.shape[0] != len(S2_BANDS):
        raise ValueError(f"expected {len(S2_BANDS)} S2 bands, got {s2.shape[0]}")
    g = s2[S2_BANDS.index("B3")].astype(np.float32)
    nir = s2[S2_BANDS.index("B8")].astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (g - nir) / (g + nir)
    out = (ndwi > threshold).astype(np.uint8)
    invalid = (g == 0) | (nir == 0) | ~np.isfinite(ndwi)
    if cloud_prob is not None:
        invalid |= cloud_mask(cloud_prob, cloud_threshold)
    out[invalid] = MASK_NODATA
    return out


def mask_clouds(mask: np.ndarray, cloud_prob: np.ndarray, threshold: int = 50) -> np.ndarray:
    """Copy of a 0/1/255 mask with cloudy pixels set to NoData (255)."""
    out = np.asarray(mask).copy()
    out[cloud_mask(cloud_prob, threshold)] = MASK_NODATA
    return out


def agreement(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Water IoU / precision / recall of `pred` against `ref` over pixels valid (not 255) in both.

    Precision = share of pred water that ref also calls water; recall = share of ref
    water that pred finds. NaN where undefined.
    """
    pred, ref = np.asarray(pred), np.asarray(ref)
    if pred.shape != ref.shape:
        raise ValueError(f"shapes differ: {pred.shape} vs {ref.shape}")
    valid = (pred != MASK_NODATA) & (ref != MASK_NODATA)
    p, r = (pred == 1) & valid, (ref == 1) & valid
    tp, fp, fn = int((p & r).sum()), int((p & ~r).sum()), int((~p & r).sum())

    def ratio(a, b):
        return a / b if b else float("nan")

    return {"iou": ratio(tp, tp + fp + fn), "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "valid_frac": float(valid.mean()), "tp": tp, "fp": fp, "fn": fn}


def load_rainfall(path) -> pd.DataFrame:
    """CSV from src.gee.rainfall -> DataFrame with a datetime 'date' column."""
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def rain_before(rain: pd.DataFrame, when: dt.datetime | dt.date, days: int = 7) -> float:
    """Total rain (mm) on the `days` calendar days before `when` (local date), excluding that day."""
    day = pd.Timestamp(when.date() if isinstance(when, dt.datetime) else when)
    sel = (rain["date"] >= day - pd.Timedelta(days=days)) & (rain["date"] < day)
    return float(rain.loc[sel, "rain_mm"].sum())
