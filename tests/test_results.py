import pytest

from src.results import RESULT_COLUMNS, append_result, load_results

ROW = {"exp": "e1", "model": "unet", "inputs": "s1", "seed": 0, "tier": "dev", "split": "test", "iou": 0.5}


def test_missing_file_gives_empty_table(tmp_path):
    table = load_results(tmp_path / "nope.csv")
    assert table.empty and list(table.columns) == RESULT_COLUMNS


def test_append_creates_and_fills_columns(tmp_path):
    path = append_result(ROW, tmp_path / "out" / "results.csv")
    table = load_results(path)
    assert list(table.columns) == RESULT_COLUMNS
    assert table.loc[0, "iou"] == 0.5 and table.loc[0, "timestamp"]


def test_replace_vs_append(tmp_path):
    path = tmp_path / "results.csv"
    append_result(ROW, path)
    append_result({**ROW, "iou": 0.6}, path)
    table = load_results(path)
    assert len(table) == 1 and table.loc[0, "iou"] == 0.6

    append_result({**ROW, "seed": 1}, path)  # different key -> new row
    append_result({**ROW, "iou": 0.7}, path, replace=False)
    assert len(load_results(path)) == 3


def test_bad_rows_rejected(tmp_path):
    with pytest.raises(ValueError):
        append_result({**ROW, "mystery": 1}, tmp_path / "r.csv")
    with pytest.raises(ValueError):
        append_result({"exp": "e1", "iou": 0.5}, tmp_path / "r.csv")
