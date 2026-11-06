import numpy as np
import pytest

from src.data.io import S2_BANDS
from src.data.preprocess import (
    clean_optical,
    clean_sar,
    normalize,
    preprocess_s1,
    preprocess_s2,
    select_s2_bands,
)

STATS = {
    "s1": {"bands": ["VV", "VH"], "mean": [-10.0, -17.0], "std": [4.0, 4.0]},
    "s2": {"bands": S2_BANDS, "mean": [1000.0 * (i + 1) for i in range(13)], "std": [500.0] * 13},
}


def test_clean_sar_fills_and_clips():
    x = np.array([[[np.nan, -40.0], [np.inf, 10.0]]], dtype=np.float32)
    out, invalid = clean_sar(x, clip=(-30.0, 5.0))
    assert np.isfinite(out).all()
    assert out.min() >= -30.0 and out.max() <= 5.0
    np.testing.assert_array_equal(invalid, [[[True, False], [True, False]]])


def test_clean_optical_marks_zero_as_invalid():
    x = np.array([[[0, 100], [200, 0]]], dtype=np.int16)
    out, invalid = clean_optical(x)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(invalid, [[[True, False], [False, True]]])


def test_normalize_per_channel():
    x = np.stack([np.full((2, 2), 3.0), np.full((2, 2), 10.0)]).astype(np.float32)
    out = normalize(x, mean=[1.0, 10.0], std=[2.0, 5.0])
    np.testing.assert_allclose(out[0], 1.0, atol=1e-5)
    np.testing.assert_allclose(out[1], 0.0, atol=1e-5)
    with pytest.raises(ValueError):
        normalize(x, mean=[0.0], std=[1.0])


def test_select_s2_bands_order():
    x = np.arange(13, dtype=np.float32).reshape(13, 1, 1) * np.ones((13, 2, 2), dtype=np.float32)
    out = select_s2_bands(x, ["B8", "B2"])
    assert out[0, 0, 0] == S2_BANDS.index("B8") and out[1, 0, 0] == S2_BANDS.index("B2")
    with pytest.raises(ValueError):
        select_s2_bands(x, ["B13"])


def test_preprocess_s1_invalid_pixels_become_zero():
    x = np.full((2, 3, 3), -10.0, dtype=np.float32)
    x[:, 0, 0] = np.nan
    out = preprocess_s1(x, STATS)
    assert np.isfinite(out).all()
    assert out[0, 0, 0] == 0.0 and out[1, 0, 0] == 0.0
    assert out[0, 1, 1] == pytest.approx(0.0, abs=1e-5)  # -10 is the VV mean
    assert out[1, 1, 1] == pytest.approx(7.0 / 4.0, abs=1e-5)  # (-10 - -17) / 4


def test_preprocess_s2_selects_and_normalizes():
    x = np.full((13, 2, 2), 2000, dtype=np.int16)
    x[:, 0, 0] = 0  # NoData
    out = preprocess_s2(x, STATS, ["B2", "B8"])
    assert out.shape == (2, 2, 2)
    assert out[0, 0, 0] == 0.0
    assert out[0, 1, 1] == pytest.approx((2000 - 2000) / 500, abs=1e-5)  # B2 mean is 2000
    assert out[1, 1, 1] == pytest.approx((2000 - 8000) / 500, abs=1e-5)  # B8 is index 7 -> mean 8000


def test_preprocess_s2_requires_s2_stats():
    with pytest.raises(KeyError):
        preprocess_s2(np.ones((13, 2, 2)), {"s1": STATS["s1"]}, ["B2"])
