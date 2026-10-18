"""Offline tests for the sampling logic in scripts/fetch_subset.py (no network)."""

import argparse
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "fetch_subset", Path(__file__).resolve().parents[1] / "scripts" / "fetch_subset.py"
)
fetch_subset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_subset)

IDS = [f"Chip_{i}" for i in range(50)]


def test_chip_ids_from_split_skips_header_and_blanks():
    csv_bytes = b"s1,label\nGhana_1_S1Hand.tif,Ghana_1_LabelHand.tif\n\nUSA_2_S1Hand.tif,USA_2_LabelHand.tif\n"
    assert fetch_subset.chip_ids_from_split(csv_bytes) == ["Ghana_1", "USA_2"]


def test_choose_is_deterministic():
    assert fetch_subset.choose(IDS, 5, 42, "train") == fetch_subset.choose(list(reversed(IDS)), 5, 42, "train")


def test_choose_depends_on_split_not_on_other_counts():
    # Each split has its own RNG: the test pick is identical regardless of other splits' sizes.
    test_pick = fetch_subset.choose(IDS, 4, 42, "test")
    assert test_pick == fetch_subset.choose(IDS, 4, 42, "test")
    assert test_pick != fetch_subset.choose(IDS, 4, 42, "train")


def test_choose_all_and_oversized_counts():
    assert fetch_subset.choose(IDS, None, 42, "train") == sorted(IDS)
    assert fetch_subset.choose(IDS, 999, 42, "train") == sorted(IDS)


def test_count_arg():
    assert fetch_subset.count_arg("all") is None
    assert fetch_subset.count_arg("ALL") is None
    assert fetch_subset.count_arg("7") == 7
    with pytest.raises(argparse.ArgumentTypeError):
        fetch_subset.count_arg("-1")
