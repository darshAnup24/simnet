"""ml/ entry point for model metadata export/validation (see schema/meta.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_ML_DIR = Path(__file__).resolve().parent
_ROOT = _ML_DIR.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from schema.meta import (  # noqa: E402
    build_metadata,
    default_latency_table,
    sidecar_path,
    validate_artifact,
    validate_metadata,
    write_metadata,
)

__all__ = [
    "build_metadata",
    "default_latency_table",
    "sidecar_path",
    "validate_artifact",
    "validate_metadata",
    "write_metadata",
]

if __name__ == "__main__":
    from schema.meta import main

    raise SystemExit(main())
