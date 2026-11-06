"""Project paths in one place.

DATA_ROOT and OUTPUT_ROOT can be redirected with the FLOOD_DATA_ROOT and
FLOOD_OUTPUT_ROOT environment variables (e.g. on the second device or Colab).
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "configs"
BASE_CONFIG = CONFIG_ROOT / "base.yaml"

DATA_ROOT = Path(os.environ.get("FLOOD_DATA_ROOT", REPO_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("FLOOD_OUTPUT_ROOT", REPO_ROOT / "outputs"))


def resolve_path(path: str | Path) -> Path:
    """Config paths are relative to the repo root, so runs work from any working directory.

    A path starting with data/ follows FLOOD_DATA_ROOT, and one starting with outputs/
    follows FLOOD_OUTPUT_ROOT, when those are set.
    """
    path = Path(path)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "data":
        return DATA_ROOT.joinpath(*path.parts[1:])
    if path.parts and path.parts[0] == "outputs":
        return OUTPUT_ROOT.joinpath(*path.parts[1:])
    return REPO_ROOT / path
