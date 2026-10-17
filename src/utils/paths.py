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
