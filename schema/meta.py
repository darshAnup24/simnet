"""Model artifact metadata contract (sidecar `<model>.meta.json`).

Builders used by the export scripts and validators used by the simulator
(C++ mirror in `sim/simnet_meta.h`), tests, CLI and UI.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .generated import schema as S


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    return p.with_name(p.name + S.SIDECAR_SUFFIX)


def default_latency_table() -> Dict[str, List[int]]:
    return {
        "fetch": list(range(0, S.NUM_CLASSES - 1)) + [-1],
        "complete": list(range(S.MIN_COMPLETE_LAT, S.MIN_COMPLETE_LAT + S.NUM_CLASSES - 1)) + [-1],
        "store": list(range(S.MIN_STORE_LAT, S.MIN_STORE_LAT + S.NUM_CLASSES - 1)) + [-1],
        "note": "index 9 (-1) is the overflow regression slot",
    }


def build_metadata(
    model_path: str | Path,
    *,
    task: str = "regression",
    framework: str = "torchscript",
    latency_table: Optional[Dict[str, Any]] = None,
    normalization: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
    created_utc: Optional[str] = None,
    model_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    p = Path(model_path)
    if task not in S.META_TASKS:
        raise ValueError(f"task must be one of {S.META_TASKS}, got {task!r}")
    if framework not in S.META_FRAMEWORKS:
        raise ValueError(f"framework must be one of {S.META_FRAMEWORKS}, got {framework!r}")
    if model_sha256 is None:
        if not p.exists():
            raise FileNotFoundError(f"model file not found: {p}")
        model_sha256 = sha256_file(p)
    meta: Dict[str, Any] = {
        "meta_schema": S.META_SCHEMA,
        "meta_schema_version": S.META_SCHEMA_VERSION,
        "feature_schema_version": S.SCHEMA_VERSION,
        "feature_spec_hash": S.SPEC_HASH,
        "record_size": S.TD_SIZE,
        "context_size": S.CONTEXT_SIZE,
        "input_shape": [1, S.ML_SIZE],
        "input_length": S.ML_SIZE,
        "task": task,
        "framework": framework,
        "num_classes": S.NUM_CLASSES,
        "min_complete_lat": S.MIN_COMPLETE_LAT,
        "min_store_lat": S.MIN_STORE_LAT,
        "outputs": list(S.LATENCY_OUTPUTS),
        "model_file": p.name,
        "model_sha256": model_sha256,
        "latency_table": latency_table if latency_table is not None else default_latency_table(),
        "normalization": normalization,
        "created_utc": created_utc or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if extra:
        meta.update(extra)
    return meta


def write_metadata(model_path: str | Path, **kwargs: Any) -> Path:
    meta = build_metadata(model_path, **kwargs)
    out = sidecar_path(model_path)
    out.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return out


def validate_metadata(meta: Any, model_path: Optional[str | Path] = None) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    if not isinstance(meta, dict):
        return {"valid": False, "errors": ["metadata must be a JSON object"], "warnings": []}

    for field in S.META_REQUIRED_FIELDS:
        if field not in meta:
            errors.append(f"missing required field: {field}")

    def check_eq(field: str, expected: Any) -> None:
        if field in meta and meta[field] != expected:
            errors.append(f"{field} mismatch: expected {expected!r}, got {meta[field]!r}")

    check_eq("meta_schema", S.META_SCHEMA)
    check_eq("meta_schema_version", S.META_SCHEMA_VERSION)
    check_eq("feature_schema_version", S.SCHEMA_VERSION)
    check_eq("feature_spec_hash", S.SPEC_HASH)
    check_eq("record_size", S.TD_SIZE)
    check_eq("context_size", S.CONTEXT_SIZE)
    check_eq("input_shape", [1, S.ML_SIZE])
    check_eq("input_length", S.ML_SIZE)
    check_eq("num_classes", S.NUM_CLASSES)
    check_eq("min_complete_lat", S.MIN_COMPLETE_LAT)
    check_eq("min_store_lat", S.MIN_STORE_LAT)

    if "outputs" in meta and list(meta["outputs"]) != list(S.LATENCY_OUTPUTS):
        errors.append(f"outputs mismatch: expected {list(S.LATENCY_OUTPUTS)!r}, got {meta['outputs']!r}")
    if "task" in meta and meta["task"] not in S.META_TASKS:
        errors.append(f"unknown task {meta['task']!r}; expected one of {S.META_TASKS}")
    if "framework" in meta and meta["framework"] not in S.META_FRAMEWORKS:
        errors.append(f"unknown framework {meta['framework']!r}; expected one of {S.META_FRAMEWORKS}")

    model_sha_ok = None
    if model_path is not None:
        p = Path(model_path)
        if not p.exists():
            errors.append(f"model file missing: {p}")
        else:
            actual = sha256_file(p)
            expected_sha = meta.get("model_sha256")
            if expected_sha != actual:
                errors.append(
                    f"model_sha256 mismatch: sidecar={expected_sha!r} actual={actual!r}"
                )
            else:
                model_sha_ok = True
            recorded_name = meta.get("model_file")
            if recorded_name and recorded_name != p.name:
                warnings.append(
                    f"model_file name in sidecar ({recorded_name}) differs from file name ({p.name})"
                )

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "model_sha256_verified": model_sha_ok,
    }


def validate_artifact(model_path: str | Path) -> Dict[str, Any]:
    p = Path(model_path)
    sc = sidecar_path(p)
    result: Dict[str, Any] = {
        "model_path": str(p),
        "sidecar_path": str(sc),
        "sidecar_exists": sc.exists(),
        "valid": False,
        "errors": [],
        "warnings": [],
    }
    if not sc.exists():
        result["errors"].append(f"missing sidecar metadata: {sc.name}")
        return result
    try:
        meta = json.loads(sc.read_text())
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"invalid sidecar JSON: {exc}")
        return result
    v = validate_metadata(meta, p)
    result.update(v)
    result["task"] = meta.get("task") if isinstance(meta, dict) else None
    result["framework"] = meta.get("framework") if isinstance(meta, dict) else None
    result["sidecar_spec_hash"] = meta.get("feature_spec_hash") if isinstance(meta, dict) else None
    return result


def _cmd_write(args: argparse.Namespace) -> int:
    kwargs: Dict[str, Any] = {"task": args.task, "framework": args.framework}
    if args.no_hash_check:
        kwargs["model_sha256"] = "disabled"
    out = write_metadata(args.model, **kwargs)
    print(f"Wrote metadata: {out}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from .artifacts import scan_model_dirs

    paths = [Path(x) for x in args.paths] or [Path.cwd()]
    failed = False
    for path in paths:
        if path.is_dir():
            report = scan_model_dirs([path])
            for item in report["artifacts"]:
                status = "PASS" if item["valid"] else "FAIL"
                print(f"[{status}] {item['model_path']}")
                for e in item["errors"]:
                    print(f"    error: {e}")
                failed = failed or not item["valid"]
            if not report["artifacts"]:
                print(f"No model artifacts found in {path}")
        else:
            res = validate_artifact(path)
            status = "PASS" if res["valid"] else "FAIL"
            print(f"[{status}] {path}")
            for e in res["errors"]:
                print(f"    error: {e}")
            failed = failed or not res["valid"]
    return 1 if failed else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SimNet model metadata sidecar tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_write = sub.add_parser("write", help="write <model>.meta.json")
    p_write.add_argument("model")
    p_write.add_argument("--task", default="regression", choices=list(S.META_TASKS))
    p_write.add_argument("--framework", default="torchscript", choices=list(S.META_FRAMEWORKS))
    p_write.add_argument("--no-hash-check", action="store_true", help="test helper: placeholder sha")
    p_write.set_defaults(func=_cmd_write)

    p_val = sub.add_parser("validate", help="validate model sidecar(s)")
    p_val.add_argument("paths", nargs="*")
    p_val.set_defaults(func=_cmd_validate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
