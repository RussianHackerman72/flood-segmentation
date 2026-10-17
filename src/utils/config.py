import copy
from pathlib import Path

import yaml

from src.utils.paths import BASE_CONFIG


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict: `override` merged onto `base`, recursing into nested dicts.

    Non-dict values (including lists) in `override` replace the base value.
    Neither input is modified.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


def load_config(path: str | Path, base_path: str | Path | None = BASE_CONFIG) -> dict:
    """Load an experiment YAML merged onto the base config.

    Pass base_path=None to load a file on its own.
    """
    path = Path(path)
    cfg = _read_yaml(path)
    if base_path is None or Path(base_path).resolve() == path.resolve():
        return cfg
    return deep_merge(_read_yaml(Path(base_path)), cfg)


def save_config(cfg: dict, out_dir: str | Path, name: str = "config.yaml") -> Path:
    """Freeze the resolved config into a run folder, so every run is reproducible."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / name
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out_path
