"""Scan model directories and validate metadata sidecars."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional

from . import ROOT
from .meta import validate_artifact

MODEL_SUFFIXES = (".pt", ".onnx", ".engine", ".plan", ".trt", ".pth")
DEFAULT_DIRS = ("bak_models", "upload", "models", "ml", "sim/build")
SKIP_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "venv", "build"}


def default_model_dirs() -> List[Path]:
    env = os.environ.get("SIMNET_MODEL_DIRS")
    if env:
        return [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    dirs = [ROOT / d for d in DEFAULT_DIRS if (ROOT / d).exists()]
    return dirs or [ROOT]


def _iter_models(base: Path, max_depth: int = 3) -> Iterable[Path]:
    base = base.resolve()
    for root, dirs, files in os.walk(base):
        rel_depth = len(Path(root).relative_to(base).parts)
        if rel_depth >= max_depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in sorted(files):
            p = Path(root) / name
            if name.endswith(".meta.json"):
                continue
            if p.suffix.lower() in MODEL_SUFFIXES:
                yield p


def scan_model_dirs(dirs: Optional[Iterable[str | Path]] = None, limit: int = 200) -> dict:
    base_dirs = [Path(d) for d in dirs] if dirs is not None else default_model_dirs()
    seen = set()
    artifacts = []
    for d in base_dirs:
        if not d.exists():
            continue
        for p in _iter_models(d):
            if p in seen:
                continue
            seen.add(p)
            artifacts.append(validate_artifact(p))
            if len(artifacts) >= limit:
                break
        if len(artifacts) >= limit:
            break
    # Orphan sidecars (metadata with no model file)
    orphans = []
    for d in base_dirs:
        if not d.exists():
            continue
        for root, dirs, files in os.walk(d):
            dirs[:] = [x for x in dirs if x not in SKIP_DIRS and not x.startswith(".")]
            for name in files:
                if name.endswith(".meta.json"):
                    model = Path(root) / name[: -len(".meta.json")]
                    if not model.exists():
                        orphans.append(str(Path(root) / name))
    valid = sum(1 for a in artifacts if a["valid"])
    return {
        "dirs": [str(d) for d in base_dirs],
        "total": len(artifacts),
        "valid": valid,
        "invalid": len(artifacts) - valid,
        "missing_sidecar": sum(
            1 for a in artifacts if not a["sidecar_exists"]
        ),
        "orphan_sidecars": sorted(orphans),
        "artifacts": artifacts,
    }
