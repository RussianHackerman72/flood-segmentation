import yaml

from src.utils.config import deep_merge, load_config, save_config
from src.utils.paths import BASE_CONFIG


def test_deep_merge_overrides_nested_and_keeps_untouched_keys():
    base = {"seed": 42, "data": {"root": "data/dev", "inputs": "s1", "s2_bands": ["B2", "B3"]}}
    override = {"data": {"inputs": "s1s2", "s2_bands": ["B8"]}}
    merged = deep_merge(base, override)

    assert merged["seed"] == 42
    assert merged["data"]["root"] == "data/dev"
    assert merged["data"]["inputs"] == "s1s2"
    assert merged["data"]["s2_bands"] == ["B8"]  # lists are replaced, not appended


def test_deep_merge_does_not_mutate_inputs():
    base = {"data": {"inputs": "s1"}}
    override = {"data": {"inputs": "s2"}}
    deep_merge(base, override)
    assert base == {"data": {"inputs": "s1"}}
    assert override == {"data": {"inputs": "s2"}}


def test_load_config_merges_experiment_onto_base(tmp_path):
    exp = tmp_path / "e1.yaml"
    exp.write_text(yaml.safe_dump({"name": "e1", "model": {"arch": "deeplabv3plus"}}))
    cfg = load_config(exp)

    assert cfg["name"] == "e1"
    assert cfg["model"]["arch"] == "deeplabv3plus"
    assert cfg["model"]["encoder"] == "resnet34"  # from base.yaml
    assert cfg["loss"]["ignore_index"] == -1


def test_base_config_loads_on_its_own():
    cfg = load_config(BASE_CONFIG)
    for key in ("seed", "data", "loader", "model", "loss", "train", "logging"):
        assert key in cfg


def test_resolve_path_is_relative_to_repo_root(tmp_path):
    from src.utils.paths import DATA_ROOT, REPO_ROOT, resolve_path

    assert resolve_path("configs/base.yaml") == REPO_ROOT / "configs" / "base.yaml"
    assert resolve_path("data/dev") == DATA_ROOT / "dev"
    assert resolve_path(tmp_path) == tmp_path


def test_save_config_round_trip(tmp_path):
    cfg = load_config(BASE_CONFIG)
    out = save_config(cfg, tmp_path / "run")
    assert load_config(out, base_path=None) == cfg
