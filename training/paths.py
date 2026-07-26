from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def configurable_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


DATA_ROOT = configurable_path("OMOK_DATA_ROOT", PROJECT_ROOT / "data" / "karesis")
GOMOCUP_ROOT = configurable_path(
    "OMOK_GOMOCUP_ROOT", PROJECT_ROOT / "data" / "gomocup"
)
TACTICS_ROOT = configurable_path(
    "OMOK_TACTICS_ROOT", PROJECT_ROOT / "data" / "tactics"
)
OUTPUT_ROOT = configurable_path("OMOK_OUTPUT_ROOT", PROJECT_ROOT / "outputs")
