"""Flood susceptibility (src/susceptibility.py): labels, spatial folds, metrics, and a tiny end-to-end run."""

import numpy as np
import pytest
import torch
from rasterio.transform import from_origin

from src import susceptibility as su
from src.predict import MASK_NODATA


def test_coarsen_and_shape_check():
    x = np.arange(36, dtype=np.float32).reshape(6, 6)
    out = su.coarsen(x, 3)
    assert out.shape == (2, 2) and out[0, 0] == pytest.approx(x[:3, :3].mean())
    with pytest.raises(ValueError):
        su.coarsen(np.zeros((5, 6)), 3)


def test_flood_labels_new_water_already_water_and_nodata():
    before = np.zeros((3, 12), np.uint8)
    during = np.zeros((3, 12), np.uint8)
    during[:, 0:3] = 1                  # cell 0: all new water -> 1
    during[:2, 3:6] = 1                 # cell 1: 6/9 new -> 1
    during[0, 6:9] = 1                  # cell 2: 3/9 new -> 0
    before[:, 9:12] = 1                 # cell 3: already water -> ignore
    during[:, 9:12] = 1
    y = su.flood_labels(before, [during])
    np.testing.assert_array_equal(y, [[1, 1, 0, -1]])

    perm = np.zeros_like(before)
    perm[:, 0:3] = 1                    # permanent water is not "new"
    assert su.flood_labels(before, [during], perm)[0, 0] == -1
    during[:, 6:9] = MASK_NODATA        # no valid pixels -> ignore
    assert su.flood_labels(before, [during])[0, 2] == -1


def test_flood_labels_union_of_flood_dates():
    before = np.zeros((3, 3), np.uint8)
    a, b = before.copy(), before.copy()
    a[:2] = 1
    b[2] = 1
    assert su.flood_labels(before, [a])[0, 0] == 1
    assert su.flood_labels(before, [a, b], share=1.0)[0, 0] == 1


def test_fold_masks_partition_and_buffer():
    shape = (60, 60)
    tests = [su.fold_masks(shape, f, n_blocks=6, n_folds=3, buffer=0)[1] for f in range(3)]
    np.testing.assert_array_equal(sum(t.astype(int) for t in tests), np.ones(shape, int))   # each cell tested once
    train, test = su.fold_masks(shape, 0, n_blocks=6, n_folds=3, buffer=2)
    assert not (train & test).any()
    gap = ~(train | test)
    assert gap.any()                                                  # the buffer removes cells from training
    # no training cell within 2 cells of a test cell
    from scipy import ndimage
    assert not (train & ndimage.binary_dilation(test, iterations=2)).any()


def test_metrics_known_values():
    y = np.array([0, 0, 1, 1])
    assert su.roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), y) == pytest.approx(0.75)
    assert su.roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == pytest.approx(0.5)
    assert np.isnan(su.roc_auc(np.ones(3), np.zeros(3)))
    assert su.average_precision(np.array([0.9, 0.8, 0.1, 0.2]), np.array([1, 1, 0, 0])) == pytest.approx(1.0)
    s = np.arange(10.0)
    y = np.zeros(10, int)
    y[[9, 0]] = 1
    assert su.capture(s, y, 0.2) == pytest.approx(0.5)               # top 2 cells hold 1 of 2 floods


def test_derive_features_handles_sea_and_distance():
    from src.gee.terrain import TERRAIN_BANDS
    raw = np.zeros((len(TERRAIN_BANDS), 8, 8), np.float32)
    names = list(TERRAIN_BANDS)
    raw[names.index("upa"), :, 0] = 100.0           # a river along the left edge
    raw[names.index("hand"), 0, :] = -np.inf        # sea row: MERIT undefined
    raw[names.index("upa"), 0, :] = -np.inf
    raw[names.index("elev"), 7, 7] = np.nan         # DEM gap -> invalid
    x, fn, valid = su.derive_features(raw, names, cell_m=30)
    assert np.isfinite(x).all() and x.shape[0] == len(fn)
    assert not valid[7, 7] and valid[0, 0]
    d = x[fn.index("dist_river_km")]
    assert d[4, 0] == 0 and d[4, 3] == pytest.approx(0.09)


def test_train_predict_and_run_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    h = w = 96
    feats = rng.normal(size=(4, h, w)).astype(np.float32)
    y1 = (feats[0] > 0.8).astype(np.int8)          # floods follow feature 0
    y2 = (feats[0] > 0.6).astype(np.int8)
    case = {"features": feats, "names": ["elev", "slope", "occurrence", "wc_40"], "valid": np.ones((h, w), bool),
            "labels": {"wave1": y1, "wave2": y2},
            "profile": {"crs": "EPSG:4326", "transform": from_origin(110, -6, 3e-4, 3e-4), "width": w, "height": h}}
    dev = torch.device("cpu")
    m = su.train_model("logreg", su.standardize(feats, case["valid"])[0], y1, dev, epochs=3, steps=20, patch=32)
    p = su.predict(m, su.standardize(feats, case["valid"])[0], dev)
    assert p.shape == (h, w) and su.roc_auc(p, y1) > 0.9

    out = su.run(case, tmp_path, seeds=(0,), epochs=1, steps=2, folds=[0], device=dev, log=lambda *_: None, buffer=2)
    assert set(out["results"]) == {"all", "terrain_only"}
    assert set(out["results"]["all"]) == {"logreg", "cnn"}
    assert (tmp_path / "metrics.json").exists() and (tmp_path / "cv_results.csv").exists()
    import rasterio
    with rasterio.open(tmp_path / "demak_2024_susceptibility_cnn.tif") as src:
        assert src.shape == (h, w) and src.dtypes[0] == "float32"


def test_event_waves_from_config():
    assert su.event_waves({"susceptibility_waves": {"w": ["a", "b"]}, "changes": {"x": ["p", "q"]}}) == {"w": ["a", "b"]}
    assert su.event_waves({"changes": {"flood": ["before", "during"]}}) == {"flood": ["during"]}


def test_transfer_uses_training_statistics(tmp_path):
    rng = np.random.default_rng(1)
    h = w = 64
    names = ["elev", "slope", "occurrence"]
    f_tr = rng.normal(size=(3, h, w)).astype(np.float32)
    f_te = f_tr + np.array([5.0, 0, 0], np.float32)[:, None, None]     # shifted elevation in the new place
    prof = {"crs": "EPSG:4326", "transform": from_origin(110, -6, 3e-4, 3e-4), "width": w, "height": h}
    valid = np.ones((h, w), bool)
    train = {"features": f_tr, "names": names, "valid": valid, "event": "a", "profile": prof,
             "labels": {"wave1": (f_tr[1] > 0.5).astype(np.int8)}}
    test = {"features": f_te, "names": names, "valid": valid, "event": "b", "profile": prof,
            "labels": {"flood": (f_te[1] > 0.5).astype(np.int8)}}
    out = su.transfer(train, test, tmp_path, seeds=(0,), epochs=3, steps=20, device=torch.device("cpu"),
                      log=lambda *_: None)
    assert out["test_event"] == "b" and set(out["results"]) == {"all", "terrain_only"}
    # slope drives the floods in both places, so even the 3-step logistic regression transfers
    assert out["results"]["all"]["logreg"]["flood"]["auc"]["mean"] > 0.8
    assert (tmp_path / "b_susceptibility_cnn.tif").exists() and (tmp_path / "transfer_metrics.json").exists()
