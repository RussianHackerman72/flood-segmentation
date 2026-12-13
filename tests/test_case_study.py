"""Phase 7 case-study helpers (src/case_study.py) and the timeline / S1-vs-S2 figures."""

import datetime as dt

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from src.case_study import (  # noqa: E402
    WIB, acquisitions, agreement, mask_clouds, ndwi_water, rain_before, scene_path, water_table,
)
from src.predict import MASK_NODATA  # noqa: E402
from src.viz.maps import plot_s1_s2_check, plot_water_timeline  # noqa: E402

T = from_origin(0, 0, 100, 100)  # 1 ha pixels in a projected CRS


def test_scene_path_matches_export_names(tmp_path):
    assert scene_path(tmp_path, "demak_2024", "during2", "s1").name == "demak_2024_during2_s1.tif"
    assert scene_path(tmp_path, "demak_2024", None, "jrc").name == "demak_2024_jrc.tif"


def test_acquisitions_convert_utc_to_wib_next_day():
    manifest = {"images": [
        {"phase": "during", "kind": "s1", "acq_time": "2024-02-08T22:17"},
        {"phase": "during", "kind": "s2", "acq_time": "2024-02-12T02:59"},
        {"phase": None, "kind": "jrc"},
    ]}
    s1 = acquisitions(manifest, "s1")
    assert list(s1) == ["during"]
    assert s1["during"] == dt.datetime(2024, 2, 9, 5, 17, tzinfo=WIB)
    assert acquisitions(manifest, "s2")["during"].date() == dt.date(2024, 2, 12)


def test_water_table_removes_permanent_water():
    a = np.array([[1, 1, 0, MASK_NODATA]], np.uint8)
    b = np.array([[0, 1, 1, 1]], np.uint8)
    perm = np.array([[1, 0, 0, 0]], np.uint8)
    dates = {"x": dt.datetime(2024, 1, 1, tzinfo=WIB)}
    df = water_table({"x": a, "y": b}, T, None, perm, dates).set_index("phase")
    assert df.loc["x", "water_km2"] == pytest.approx(0.02)
    assert df.loc["x", "water_outside_permanent_km2"] == pytest.approx(0.01)
    assert df.loc["y", "water_outside_permanent_km2"] == pytest.approx(0.03)
    assert df.loc["x", "nodata_frac"] == pytest.approx(0.25)
    assert df.loc["x", "date"] == dt.date(2024, 1, 1) and df.loc["y", "date"] is None


def test_ndwi_water_flags_water_clouds_and_nodata():
    s2 = np.full((13, 1, 4), 1000, np.int16)
    s2[2, 0, 0], s2[7, 0, 0] = 1500, 500    # B3 > B8 -> water
    s2[2, 0, 1], s2[7, 0, 1] = 500, 3000    # vegetation -> dry
    s2[:, 0, 3] = 0                          # S2 NoData
    cloud = np.array([[0, 0, 90, 0]], np.uint8)
    np.testing.assert_array_equal(ndwi_water(s2, cloud), [[1, 0, MASK_NODATA, MASK_NODATA]])
    with pytest.raises(ValueError):
        ndwi_water(s2[:4])


def test_mask_clouds():
    m = np.array([[1, 0, 1]], np.uint8)
    np.testing.assert_array_equal(mask_clouds(m, np.array([[0, 80, 10]])), [[1, MASK_NODATA, 1]])


def test_agreement_ignores_nodata_in_either_mask():
    pred = np.array([1, 1, 0, 0, 1, MASK_NODATA], np.uint8)
    ref = np.array([1, 0, 1, 0, MASK_NODATA, 1], np.uint8)
    a = agreement(pred, ref)
    assert (a["tp"], a["fp"], a["fn"]) == (1, 1, 1)
    assert a["iou"] == pytest.approx(1 / 3) and a["precision"] == 0.5 and a["recall"] == 0.5
    assert a["valid_frac"] == pytest.approx(4 / 6)
    assert np.isnan(agreement(np.zeros(3, np.uint8), np.zeros(3, np.uint8))["iou"])


def test_rain_before_sums_the_previous_days():
    rain = pd.DataFrame({"date": pd.date_range("2024-03-10", periods=7), "rain_mm": [1, 2, 3, 4, 5, 6, 7]})
    # 7 days before 16 Mar = 9..15 Mar; the series starts on the 10th
    assert rain_before(rain, dt.datetime(2024, 3, 16, 5, 17, tzinfo=WIB), days=7) == pytest.approx(21)
    assert rain_before(rain, dt.date(2024, 3, 16), days=2) == pytest.approx(11)


def test_s2_rgb_stretch_ignores_excluded_clouds():
    from src.viz.plots import s2_rgb

    s2 = np.full((13, 10, 10), 500, np.int16)
    s2[:, :, :5] = 400
    s2[:, :3] = 9000                         # bright cloud rows
    cloud = np.zeros((10, 10), bool)
    cloud[:3] = True
    plain, clear = s2_rgb(s2), s2_rgb(s2, exclude=cloud)
    # without the cloud mask the ground is squashed into the dark end; with it, ground spans the range
    assert plain[5:, 5:].max() < 0.1
    assert clear[5:, 5:].min() == pytest.approx(1.0) and clear[5:, :5].max() == pytest.approx(0.0)


def test_case_study_figures_render():
    table = pd.DataFrame({"phase": ["before", "during"], "date": [dt.date(2024, 1, 28), dt.date(2024, 2, 9)],
                          "water_outside_permanent_km2": [100.0, 180.0]})
    rain = pd.DataFrame({"date": pd.date_range("2024-01-20", periods=25), "rain_mm": np.arange(25.0)})
    fig = plot_water_timeline(table, rain, {"breach 1": dt.date(2024, 2, 8)}, title="t")
    assert len(fig.axes) == 2
    matplotlib.pyplot.close(fig)

    m = np.zeros((10, 10), np.uint8)
    m[:3] = 1
    m[-1] = MASK_NODATA
    fig = plot_s1_s2_check(np.zeros((10, 10, 3)), np.zeros((10, 10), bool), {"S2 model": m, "S1": m, "NDWI": m})
    assert sum(ax.axison for ax in fig.axes) == 5
    matplotlib.pyplot.close(fig)


def test_event_tz_and_grid_shape():
    from src.case_study import event_tz
    from src.gee.export_indonesia import grid_shape

    tz = event_tz({"timezone": {"name": "WITA", "utc_offset": 8}})
    m = {"images": [{"phase": "during", "kind": "s1", "acq_time": "2021-01-20T22:00"}]}
    assert acquisitions(m, "s1", tz)["during"] == dt.datetime(2021, 1, 21, 6, 0, tzinfo=tz)
    assert event_tz({}) == WIB
    # 0.45 deg boxes: 5010 px at 10 m and exactly 1/3 of that at 30 m (what Earth Engine exports)
    assert grid_shape([110.45, -7.15, 110.90, -6.70], 10) == (5010, 5010)
    assert grid_shape([114.47, -3.62, 114.92, -3.17], 30) == (1670, 1670)
