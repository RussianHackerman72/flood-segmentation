import numpy as np
import pytest

from src.data.io import chip_id_from_filename, country_from_chip_id, load_split, read_label, read_tif


def test_chip_id_and_country_parsing():
    assert chip_id_from_filename("Ghana_103272_S1Hand.tif") == "Ghana_103272"
    assert chip_id_from_filename("some/dir/USA_1_S1Hand.tif") == "USA_1"
    assert country_from_chip_id("Sri-Lanka_249079") == "Sri-Lanka"
    with pytest.raises(ValueError):
        chip_id_from_filename("Ghana_103272_LabelHand.tif")


def test_load_split_reads_records(tier):
    train = load_split(tier, "train")
    assert [r.chip_id for r in train] == ["Ghana_1", "Sri-Lanka_2", "USA_3"]
    assert [r.country for r in train] == ["Ghana", "Sri-Lanka", "USA"]
    assert all(r.s1.exists() and r.label.exists() and r.has_s2 for r in train)
    assert all(r.jrc is None and r.otsu is None for r in train)
    assert len(load_split(tier, "test")) == 1


def test_load_split_without_s2(tier_no_s2):
    records = load_split(tier_no_s2, "train")
    assert records and not any(r.has_s2 for r in records)


def test_missing_split_csv_gives_helpful_error(tier):
    with pytest.raises(FileNotFoundError, match="fetch_subset.py"):
        load_split(tier, "bolivia")


def test_missing_chip_file_is_reported(tier):
    (tier / "LabelHand" / "USA_3_LabelHand.tif").unlink()
    with pytest.raises(FileNotFoundError, match="USA_3_LabelHand"):
        load_split(tier, "train")


def test_unknown_split_rejected(tier):
    with pytest.raises(ValueError):
        load_split(tier, "training")


def test_read_tif_and_label(tier):
    rec = load_split(tier, "train")[0]
    s1, profile = read_tif(rec.s1)
    assert s1.shape == (2, 8, 8) and s1.dtype == np.float32
    assert str(profile["crs"]) == "EPSG:4326"
    label = read_label(rec.label)
    assert label.shape == (8, 8) and label.dtype == np.int16
    assert set(np.unique(label)) <= {-1, 0, 1}
