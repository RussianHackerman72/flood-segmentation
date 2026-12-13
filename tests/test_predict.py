"""Phase 7: tiled prediction, GeoTIFF output, areas, change maps, event config and map figures."""

import json
import math

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rasterio  # noqa: E402
import torch  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from src.gee.export_indonesia import (  # noqa: E402
    event_phases, get_event, grid_transform, load_events, output_name, phase_window, validate_event,
)
from src.predict import (  # noqa: E402
    MASK_NODATA, area_km2, change_classes, flooded_area_km2, load_inputs, pixel_area_m2, predict_array,
    predict_geotiff, stitch_tiles, tile_offsets, tile_raster, water_area_km2,
)
from src.viz.maps import change_to_rgb, flood_change_map, overlay_mask, plot_before_during_after  # noqa: E402

DEG10M = 10 / 111_320


class Channel0Model(torch.nn.Module):
    """Stand-in model: logit = first input channel, so the probability is sigmoid(channel 0)."""

    def forward(self, x):
        return x[:, :1]


def _cfg(stats_path, inputs="s1"):
    return {
        "name": "fake_exp",
        "data": {"inputs": inputs, "s2_bands": ["B2", "B3", "B4", "B8"], "stats": str(stats_path),
                 "sar_clip": [-30.0, 5.0], "s2_clip": None},
        "train": {"amp": "auto"},
    }


@pytest.fixture
def stats_path(tmp_path):
    s2_bands = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]
    stats = {"s1": {"bands": ["VV", "VH"], "mean": [-10.0, -17.0], "std": [4.0, 4.0]},
             "s2": {"bands": s2_bands, "mean": [1000.0] * 13, "std": [500.0] * 13}}
    p = tmp_path / "stats.json"
    p.write_text(json.dumps(stats))
    return p


def _write_geo(path, arr, nodata=None, origin=(110.55, -6.72)):
    """GeoTIFF on a 10 m EPSG:4326 grid like the GEE exports."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count, h, w = arr.shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=count, dtype=arr.dtype,
                       crs="EPSG:4326", transform=from_origin(origin[0], origin[1], DEG10M, DEG10M),
                       nodata=nodata) as dst:
        dst.write(arr)
    return path


# --------------------------------------------------------------------------- tiling


@pytest.mark.parametrize("shape", [(512, 512), (700, 1100), (100, 80), (513, 1025), (1500, 600)])
@pytest.mark.parametrize("overlap", [0, 64])
def test_tile_then_stitch_is_identity(shape, overlap):
    rng = np.random.default_rng(0)
    arr = rng.random((2,) + shape).astype(np.float32)
    tiles, offsets = tile_raster(arr, tile=512, overlap=overlap)
    assert all(t.shape == (2, 512, 512) for t in tiles)
    back = stitch_tiles([t[0] for t in tiles], offsets, shape, tile=512, overlap=overlap)
    np.testing.assert_allclose(back, arr[0], rtol=0, atol=1e-6)


def test_tile_offsets_cover_the_grid_and_end_flush():
    offsets = tile_offsets((1000, 700), tile=512, overlap=64)
    rows, cols = sorted({r for r, _ in offsets}), sorted({c for _, c in offsets})
    assert rows == [0, 448, 488] and cols == [0, 188]
    covered = np.zeros((1000, 700), bool)
    for r, c in offsets:
        covered[r:r + 512, c:c + 512] = True
    assert covered.all()


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        tile_offsets((600, 600), tile=512, overlap=512)


def test_stitch_averages_overlaps():
    # two 4x4 tiles overlapping in columns 2-3 of a 4x6 grid: the overlap gets the mean
    offsets = [(0, 0), (0, 2)]
    out = stitch_tiles([np.zeros((4, 4)), np.ones((4, 4))], offsets, (4, 6), tile=4)
    np.testing.assert_allclose(out[:, :2], 0)
    np.testing.assert_allclose(out[:, 2:4], 0.5)
    np.testing.assert_allclose(out[:, 4:], 1)


def test_predict_array_puts_every_pixel_back_in_place():
    rng = np.random.default_rng(1)
    image = rng.normal(size=(2, 700, 900)).astype(np.float32)
    prob = predict_array(Channel0Model(), image, torch.device("cpu"), tile=256, overlap=32, batch_size=3)
    np.testing.assert_allclose(prob, 1 / (1 + np.exp(-image[0])), atol=1e-5)


def test_predict_array_averages_an_ensemble():
    class Const(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, x):
            return torch.full_like(x[:, :1], self.v)

    prob = predict_array([Const(-50.0), Const(50.0)], np.zeros((2, 300, 300), np.float32), torch.device("cpu"),
                         tile=256, overlap=32)
    np.testing.assert_allclose(prob, 0.5, atol=1e-6)


# --------------------------------------------------------------------------- inputs + GeoTIFF


def test_predict_geotiff_keeps_georeferencing_and_marks_nodata(tmp_path, stats_path):
    h, w = 300, 650
    s1 = np.full((2, h, w), -25.0, np.float32)  # dark = water-like backscatter
    s1[:, :, w // 2:] = 0.0                      # bright right half
    s1[:, :10, :10] = -9999.0                    # GEE export NoData
    s1[:, -5:, -5:] = np.nan
    src = _write_geo(tmp_path / "scene_s1.tif", s1, nodata=-9999.0)

    # logit = normalized VV = (VV + 10) / 4: VV = -25 -> -3.75 (dry), VV = 0 -> 2.5 (water)
    out = tmp_path / "out" / "mask.tif"
    summary = predict_geotiff(None, out, s1_path=src, tile=256, overlap=32, prob_path=tmp_path / "out" / "prob.tif",
                              loaded=([Channel0Model()], _cfg(stats_path), torch.device("cpu")))

    with rasterio.open(src) as a, rasterio.open(out) as b:
        assert (b.width, b.height, b.crs, b.count, b.dtypes[0]) == (a.width, a.height, a.crs, 1, "uint8")
        assert b.transform.almost_equals(a.transform)
        assert b.nodata == MASK_NODATA
        mask = b.read(1)
    assert (mask[:10, :10] == MASK_NODATA).all() and (mask[-5:, -5:] == MASK_NODATA).all()
    assert (mask[20:, 20:w // 2 - 20] == 0).all()
    assert (mask[20:-20, w // 2 + 20:-20] == 1).all()
    assert summary["water_area_km2"] == pytest.approx(water_area_km2(mask, b.transform, b.crs))
    assert 0 < summary["water_area_km2"] < summary["valid_area_km2"]
    with rasterio.open(tmp_path / "out" / "prob.tif") as p:
        assert p.dtypes[0] == "float32" and np.isnan(p.read(1)[0, 0])


def test_load_inputs_s1s2_stacks_channels_and_checks_grid(tmp_path, stats_path):
    s1 = _write_geo(tmp_path / "s1.tif", np.full((2, 40, 50), -12.0, np.float32))
    s2_arr = np.full((13, 40, 50), 1500, np.int16)
    s2_arr[:, 0, 0] = 0
    s2 = _write_geo(tmp_path / "s2.tif", s2_arr, nodata=0)
    image, invalid, _ = load_inputs(_cfg(stats_path, "s1s2"), s1, s2)
    assert image.shape == (6, 40, 50)
    assert invalid[0, 0] and invalid.sum() == 1
    np.testing.assert_allclose(image[2:, 1, 1], 1.0, atol=1e-5)  # (1500 - 1000) / 500

    shifted = _write_geo(tmp_path / "s2_shifted.tif", s2_arr, nodata=0, origin=(110.56, -6.72))
    with pytest.raises(ValueError, match="same pixel grid"):
        load_inputs(_cfg(stats_path, "s1s2"), s1, shifted)


def test_load_inputs_needs_the_runs_modalities(tmp_path, stats_path):
    s1 = _write_geo(tmp_path / "s1.tif", np.zeros((2, 8, 8), np.float32))
    with pytest.raises(ValueError, match="--s2"):
        load_inputs(_cfg(stats_path, "s2"), s1_path=s1)


# --------------------------------------------------------------------------- areas


def test_area_projected_pixels():
    mask = np.zeros((50, 50), np.uint8)
    mask[:10, :10] = 1
    mask[-1, -1] = MASK_NODATA
    t = from_origin(500_000, 9_000_000, 10, 10)
    assert water_area_km2(mask, t, "EPSG:32749") == pytest.approx(100 * 100 / 1e6)
    assert water_area_km2(mask, t, None) == pytest.approx(0.01)


def test_area_geographic_matches_the_spherical_formula():
    # one 1x1 degree cell from the equator to 1 N: R^2 * dlon * (sin 1 deg - sin 0)
    r = 6_371_008.8
    expected = r ** 2 * math.radians(1) * math.sin(math.radians(1)) / 1e6
    assert area_km2(np.ones((1, 1), bool), from_origin(110, 1, 1, 1), "EPSG:4326") == pytest.approx(expected)
    assert expected == pytest.approx(12_364, rel=1e-3)


def test_geographic_pixel_area_near_demak_is_about_100_m2():
    rows = pixel_area_m2(from_origin(110.55, -6.72, DEG10M, DEG10M), "EPSG:4326", height=3)
    # on the mean sphere one degree is R * pi / 180 m (a little less than the 111,320 m used to size
    # the export grid), and east-west the pixel shrinks by cos(latitude)
    side = DEG10M * 6_371_008.8 * math.pi / 180
    np.testing.assert_allclose(rows, side ** 2 * math.cos(math.radians(6.72)), rtol=1e-4)
    np.testing.assert_allclose(rows, 100, rtol=0.01)


def test_rotated_transform_is_rejected():
    with pytest.raises(ValueError):
        pixel_area_m2(rasterio.Affine(10, 1, 0, 0, -10, 0))


# --------------------------------------------------------------------------- change classes


def test_change_classes_and_flooded_area():
    before = np.array([[0, 0, 1, 1, 0, MASK_NODATA]], np.uint8)
    during = np.array([[0, 1, 1, 0, 1, 1]], np.uint8)
    perm = np.array([[0, 0, 0, 0, 1, 0]], np.uint8)
    change = change_classes(before, during, perm)
    np.testing.assert_array_equal(change, [[0, 2, 1, 3, 1, MASK_NODATA]])
    t = from_origin(0, 0, 100, 100)  # 1 ha pixels
    assert flooded_area_km2(during, before, t, None, perm) == pytest.approx(0.01)
    assert flooded_area_km2(during, before, t, None) == pytest.approx(0.02)  # without JRC, pixel 4 is new too


def test_change_classes_shape_mismatch():
    with pytest.raises(ValueError):
        change_classes(np.zeros((2, 2)), np.zeros((2, 3)))


# --------------------------------------------------------------------------- event config (no Earth Engine)


def test_events_config_loads_and_is_valid():
    events = load_events()
    assert {"jakarta_2020", "demak_2024"} <= set(events)
    ev = get_event("demak_2024")
    assert ev["scale_m"] == 10 and ev["crs"] == "EPSG:4326" and ev["drive_folder"]
    phases = event_phases(ev)
    assert phases[0] == "before" and phases[-1] == "after" and {"during", "during2"} <= set(phases)
    windows = [phase_window(ev, p) for p in phases]
    for start, end, target in windows:
        assert start <= target < end
    targets = [t for _, _, t in windows]
    assert targets == sorted(targets), "windows should be listed in time order"


def test_validate_event_rejects_bad_input():
    win = {"start": "2024-02-01", "end": "2024-03-01", "target": "2024-02-10"}
    good = {"name": "x", "bbox": [110, -7, 111, -6], "orbit": "DESCENDING", "windows": {"during": win}}
    validate_event(good)
    with pytest.raises(ValueError, match="bbox"):
        validate_event({**good, "bbox": [111, -7, 110, -6]})
    with pytest.raises(ValueError, match="orbit"):
        validate_event({**good, "orbit": "BOTH"})
    with pytest.raises(ValueError, match="outside"):
        validate_event({**good, "windows": {"during": {**win, "target": "2024-04-01"}}})
    with pytest.raises(ValueError, match="windows"):
        validate_event({k: v for k, v in good.items() if k != "windows"})
    with pytest.raises(ValueError, match="phase name"):
        validate_event({**good, "windows": {"during_2": win}})
    with pytest.raises(KeyError, match="no 'after' window"):
        phase_window(good, "after")


def test_grid_transform_and_names():
    t = grid_transform([110.55, -6.98, 110.90, -6.72], 10, "EPSG:4326")
    assert t[0] == pytest.approx(DEG10M) and t[4] == pytest.approx(-DEG10M)
    assert (t[2], t[5]) == (110.55, -6.72)
    assert grid_transform([0, 0, 1, 1], 10, "EPSG:32749") is None
    assert output_name("demak_2024", "during", "s1") == "demak_2024_during_s1"
    assert output_name("demak_2024", None, "jrc") == "demak_2024_jrc"


# --------------------------------------------------------------------------- map figures


def test_overlay_mask_colors():
    sar = np.full((4, 4), -12.5, np.float32)
    mask = np.zeros((4, 4), np.uint8)
    mask[0, 0], mask[1, 1] = 1, MASK_NODATA
    rgb = overlay_mask(sar, mask)
    assert rgb.shape == (4, 4, 3)
    assert np.allclose(rgb[2, 2], 0.5)                 # -12.5 dB is mid-grey on the (-25, 0) stretch
    assert rgb[0, 0, 2] > rgb[0, 0, 0]                 # water tinted blue
    assert not np.allclose(rgb[1, 1], rgb[2, 2])       # NoData drawn differently


def test_change_to_rgb_and_flood_change_map():
    before = np.zeros((20, 20), np.uint8)
    during = np.zeros((20, 20), np.uint8)
    during[:5] = 1
    rgb = change_to_rgb(change_classes(before, during))
    assert rgb.shape == (20, 20, 3)
    fig, ax, change = flood_change_map(before, during, from_origin(110, -6, DEG10M, DEG10M), "EPSG:4326")
    assert (change[:5] == 2).all() and (change[5:] == 0).all()
    assert len(ax.get_legend().get_texts()) == 4
    matplotlib.pyplot.close(fig)


def test_plot_before_during_after(tmp_path):
    paths, masks = {}, {}
    for phase in ("before", "during"):
        paths[phase] = _write_geo(tmp_path / f"{phase}_s1.tif", np.full((2, 30, 40), -15.0, np.float32))
        m = np.zeros((1, 30, 40), np.uint8)
        m[0, :10] = 1
        masks[phase] = _write_geo(tmp_path / f"{phase}_mask.tif", m, nodata=MASK_NODATA)
    fig = plot_before_during_after(paths, masks, title="test")
    assert len(fig.axes) == 4
    # row-major: SAR before, SAR during, mask before, mask during
    assert all("km²" in fig.axes[i].get_title(loc="left") for i in (2, 3))
    matplotlib.pyplot.close(fig)
