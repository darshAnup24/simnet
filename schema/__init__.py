"""SimNet schema package: single source of truth for feature/context/model contracts."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = Path(__file__).resolve().parent / "simnet_schema.json"


def load_raw_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text())


__all__ = ["ROOT", "SCHEMA_PATH", "load_raw_schema"]
