"""Local website for presenting the project: results showcase + live flood mapping.

    python -m app.server                  # http://127.0.0.1:8000
    python -m app.server --port 8080 --device cpu

Static pages come from app/static (build their data with `python -m app.build_assets`).
The /api routes run the trained seed ensembles from outputs/<exp>_s<seed>/ on the GPU if
there is one. Everything is local: no CDN, no external requests, so it works offline.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.build_assets import ASSETS, EXPERIMENTS, REPO, SAMPLES, run_dirs
from app.render import data_url, error_map, label_map, prob_map, sar_grey, thin, water_map, water_overlay
from src.data.io import S1_BANDS, S2_BANDS, load_split, read_label
from src.predict import MASK_NODATA, _read_s1, area_km2, load_inputs, load_runs, predict_array, write_mask
from src.utils.device import amp_enabled
from src.viz.plots import s2_rgb

STATIC = REPO / "app" / "static"
DATA_ROOT = REPO / "data" / "work"
MAX_UPLOAD_PX = 6000          # longest side of an uploaded raster
MAX_UPLOAD_MB = 400
DISPLAY_PX = 1400             # uploaded results are thinned to this for the browser
THRESHOLD = 0.5

app = FastAPI(title="Flood mapping with Sentinel-1/2", docs_url="/api/docs", redoc_url=None)
_state = {"device": None}
_model_lock = threading.Lock()
_downloads: OrderedDict[str, tuple[bytes, str]] = OrderedDict()   # token -> (GeoTIFF bytes, filename)
_loaded: set[str] = set()   # experiments whose models are in memory


def device() -> torch.device:
    if _state["device"] is None:
        _state["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _state["device"]


# --------------------------------------------------------------------------- models and chips


@lru_cache(maxsize=None)
def get_models(exp: str):
    """(models, cfg, device) for an experiment's seed ensemble; loaded once, then cached."""
    if exp not in EXPERIMENTS:
        raise HTTPException(404, f"unknown experiment {exp!r}")
    dirs = [d for d in run_dirs(exp) if (d / "best.pt").exists()]
    if not dirs:
        raise HTTPException(503, f"no trained runs for {exp} under outputs/ on this machine")
    return load_runs(dirs, device())


@lru_cache(maxsize=1)
def test_chips() -> dict:
    return {r.chip_id: r for r in load_split(DATA_ROOT, "test")}


def get_chip(chip_id: str):
    chip = test_chips().get(chip_id)   # lookup in a fixed list: ids never become paths directly
    if chip is None:
        raise HTTPException(404, f"unknown test chip {chip_id!r}")
    return chip


def _run(exp: str, s1=None, s2=None):
    models, cfg, dev = get_models(exp)
    image, invalid, profile = load_inputs(cfg, s1, s2)
    t0 = time.perf_counter()
    with _model_lock:   # one GPU job at a time
        prob = predict_array(models, image, dev, batch_size=4, use_amp=amp_enabled(dev, cfg["train"].get("amp", "auto")))
        if dev.type == "cuda":
            torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    mask = (prob > THRESHOLD).astype(np.uint8)
    mask[invalid] = MASK_NODATA
    return prob, mask, invalid, profile, ms, len(models)


def _scores(mask: np.ndarray, label: np.ndarray) -> dict:
    valid = (label >= 0) & (mask != MASK_NODATA)
    p, t = (mask == 1) & valid, (label == 1) & valid
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())

    def r(a, b):
        return a / b if b else None

    return {"iou": r(tp, tp + fp + fn), "precision": r(tp, tp + fp), "recall": r(tp, tp + fn),
            "tp": tp, "fp": fp, "fn": fn}


# --------------------------------------------------------------------------- API


@app.get("/api/status")
def status():
    dev = device()
    avail = {e: all((d / "best.pt").exists() for d in run_dirs(e)) for e in EXPERIMENTS}
    return {"device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "experiments": avail, "loaded": sorted(_loaded), "assets_built": (ASSETS / "results.json").exists()}


@app.post("/api/warmup/{exp}")
def warmup(exp: str):
    t0 = time.perf_counter()
    models, _, _ = get_models(exp)
    _loaded.add(exp)
    return {"exp": exp, "n_models": len(models), "load_ms": (time.perf_counter() - t0) * 1000}


@lru_cache(maxsize=64)
def _chip_images(chip_id: str) -> dict:
    chip = get_chip(chip_id)
    s1, _ = _read_s1(chip.s1)
    out = {"vh": data_url(sar_grey(s1[S1_BANDS.index("VH")])), "vv": data_url(sar_grey(s1[S1_BANDS.index("VV")])),
           "label": data_url(label_map(read_label(chip.label))), "rgb": None}
    if chip.s2 is not None:
        with rasterio.open(chip.s2) as src:
            out["rgb"] = data_url(s2_rgb(src.read()))
    return out


@app.get("/api/chips/{chip_id}")
def chip_images(chip_id: str):
    chip = get_chip(chip_id)
    return {"id": chip.chip_id, "country": chip.country, "has_s2": chip.has_s2, **_chip_images(chip_id)}


@lru_cache(maxsize=64)
def _thumb(chip_id: str) -> bytes:
    from app.render import png_bytes
    chip = get_chip(chip_id)
    if chip.s2 is not None:
        with rasterio.open(chip.s2) as src:
            rgb = s2_rgb(src.read()[:, ::4, ::4])
    else:
        s1, _ = _read_s1(chip.s1)
        rgb = sar_grey(s1[S1_BANDS.index("VH"), ::4, ::4])
    return png_bytes(rgb)


@app.get("/api/chips/{chip_id}/thumb.png")
def chip_thumb(chip_id: str):
    return Response(_thumb(chip_id), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


class ChipRequest(BaseModel):
    chip_id: str
    exp: str = "e1_unet_s1"


@app.post("/api/predict/chip")
def predict_chip(req: ChipRequest):
    chip = get_chip(req.chip_id)
    models, cfg, _ = get_models(req.exp)
    _loaded.add(req.exp)
    needs_s2 = cfg["data"]["inputs"] in ("s2", "s1s2")
    if needs_s2 and chip.s2 is None:
        raise HTTPException(400, f"{chip.chip_id} has no Sentinel-2 image; pick an S1-only model")
    prob, mask, invalid, profile, ms, n = _run(req.exp, chip.s1, chip.s2 if needs_s2 else None)
    label = read_label(chip.label)
    s1, _ = _read_s1(chip.s1)
    return {
        "chip_id": chip.chip_id, "exp": req.exp, "n_models": n, "runtime_ms": ms, "device": str(device()),
        "scores": _scores(mask, label),
        "water_km2": area_km2(mask == 1, profile["transform"], profile["crs"]),
        "label_water_km2": area_km2(label == 1, profile["transform"], profile["crs"]),
        "images": {
            "prob": data_url(prob_map(prob, invalid)),
            "overlay": data_url(water_overlay(sar_grey(s1[S1_BANDS.index("VH")]), mask)),
            "errors": data_url(error_map(np.where(mask == MASK_NODATA, 0, mask), label)),
        },
    }


@app.post("/api/predict/upload")
async def predict_upload(file: UploadFile = File(...), exp: str = Form("auto")):
    """Predict on an uploaded GeoTIFF: 2 bands = S1 (VV, VH in dB), 13 bands = S2 L1C."""
    if not (file.filename or "").lower().endswith((".tif", ".tiff")):
        raise HTTPException(400, "upload a GeoTIFF (.tif)")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.tif"
        size = 0
        with open(path, "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1e6:
                    raise HTTPException(413, f"file is over {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        try:
            with rasterio.open(path) as src:
                count, shape, crs = src.count, src.shape, src.crs
        except rasterio.errors.RasterioIOError as e:
            raise HTTPException(400, f"not a readable GeoTIFF: {e}") from None
        if max(shape) > MAX_UPLOAD_PX:
            raise HTTPException(413, f"raster is {shape[1]}×{shape[0]} px; the limit is {MAX_UPLOAD_PX} px per side")
        if count == len(S1_BANDS):
            kind, s1, s2 = "s1", path, None
        elif count == len(S2_BANDS):
            kind, s1, s2 = "s2", None, path
        else:
            raise HTTPException(400, f"expected 2 bands (S1 VV, VH in dB) or 13 bands (S2), got {count}")
        if exp == "auto":
            exp = "e1_unet_s1" if kind == "s1" else "e2_unet_s2"
        if EXPERIMENTS.get(exp, {}).get("inputs") != kind:
            raise HTTPException(400, f"{exp} does not take {kind.upper()}-only input; use "
                                     f"{'e1_unet_s1' if kind == 's1' else 'e2_unet_s2'}")
        _loaded.add(exp)
        prob, mask, invalid, profile, ms, n = _run(exp, s1, s2)
        if kind == "s1":
            raw, _ = _read_s1(path)
            backdrop = sar_grey(thin(raw[S1_BANDS.index("VH")], DISPLAY_PX))
        else:
            with rasterio.open(path) as src:
                k = max(1, int(np.ceil(max(shape) / DISPLAY_PX)))
                backdrop = (s2_rgb(src.read()[:, ::k, ::k]) * 255).astype(np.uint8)
        out_tif = Path(tmp) / "mask.tif"
        write_mask(out_tif, mask, profile)
        token = uuid.uuid4().hex
        _downloads[token] = (out_tif.read_bytes(), f"{Path(file.filename).stem}_{exp}_water.tif")
        while len(_downloads) > 10:
            _downloads.popitem(last=False)
    transform = profile["transform"]
    geo = crs is not None
    return {
        "filename": file.filename, "kind": kind, "exp": exp, "n_models": n, "runtime_ms": ms,
        "device": str(device()), "shape": list(shape), "crs": str(crs) if geo else None,
        "water_km2": area_km2(mask == 1, transform, crs) if geo else None,
        "valid_km2": area_km2(mask != MASK_NODATA, transform, crs) if geo else None,
        "water_frac": float((mask == 1).sum() / max(1, (mask != MASK_NODATA).sum())),
        "nodata_frac": float(invalid.mean()),
        "images": {"backdrop": data_url(backdrop), "overlay": data_url(water_overlay(backdrop, thin(mask, DISPLAY_PX))),
                   "mask": data_url(water_map(thin(mask, DISPLAY_PX))), "prob": data_url(prob_map(thin(prob, DISPLAY_PX)))},
        "download": f"/api/download/{token}",
    }


@app.get("/api/download/{token}")
def download(token: str):
    if token not in _downloads:
        raise HTTPException(404, "result expired; run the prediction again")
    data, name = _downloads[token]
    return Response(data, media_type="image/tiff", headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/samples/{name}")
def sample(name: str):
    files = {p.name: p for p in SAMPLES.glob("*.tif")}   # only files that are in app/samples
    if name not in files:
        raise HTTPException(404, "no such sample")
    return FileResponse(files[name], media_type="image/tiff", filename=name)


@app.get("/api/samples")
def samples():
    return [{"name": p.name, "mb": p.stat().st_size / 1e6} for p in sorted(SAMPLES.glob("*.tif"))]


@app.middleware("http")
async def _revalidate_static(request, call_next):
    """Make browsers re-check the page, script and data on each load, so a rebuild always shows."""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Serve the project website locally.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--warm", nargs="*", default=["e1_unet_s1"], help="experiments to load at start-up")
    args = ap.parse_args()
    if args.device:
        _state["device"] = torch.device(args.device)
    if not (ASSETS / "results.json").exists():
        print("note: site data not built yet; run  python -m app.build_assets")
    for exp in args.warm:
        try:
            warmup(exp)
            print(f"loaded {exp} on {device()}")
        except HTTPException as e:
            print(f"could not load {exp}: {e.detail}")
    print(f"open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
