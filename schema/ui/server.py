#!/usr/bin/env python3
"""Local UI/API to inspect the SimNet P1 contract (schema, parity, artifacts)."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schema import load_raw_schema  # noqa: E402
from schema.artifacts import default_model_dirs, scan_model_dirs  # noqa: E402
from schema.generated import schema as S  # noqa: E402
from schema.meta import default_latency_table, validate_artifact  # noqa: E402
from schema.parity import (  # noqa: E402
    ensure_extractor,
    EXTRACTOR_BIN,
    default_cases,
    fixture_text,
    run_parity,
)
from schema.context import build_context  # noqa: E402

UI_DIR = Path(__file__).resolve().parent
MAX_BODY = 1 << 20


def _schema_payload() -> Dict[str, Any]:
    raw = load_raw_schema()
    fields = raw["record"]["fields"]
    groups: Dict[str, List[int]] = {}
    for f in fields:
        groups.setdefault(f["group"], []).append(f["index"])
    gen_py = ROOT / "schema" / "generated" / "schema.py"
    gen_cpp = ROOT / "sim" / "simnet_schema.h"
    return {
        "raw": raw,
        "version": S.SCHEMA_VERSION,
        "spec_hash": S.SPEC_HASH,
        "record": raw["record"],
        "groups": [
            {"name": name, "count": len(indices), "indices": indices}
            for name, indices in groups.items()
        ],
        "context": raw["context"],
        "labels": raw["labels"],
        "special_bits": raw["special_bits"],
        "runtime_updated_fields": raw["runtime_updated_fields"],
        "model_metadata": raw["model_metadata"],
        "generated": {
            "python": str(gen_py.relative_to(ROOT)) if gen_py.exists() else None,
            "cpp": str(gen_cpp.relative_to(ROOT)) if gen_cpp.exists() else None,
            "python_exists": gen_py.exists(),
            "cpp_exists": gen_cpp.exists(),
        },
        "latency_table": default_latency_table(),
        "project_root": str(ROOT),
    }


def _demo_context_payload(case_name: str = "small_mixed") -> Dict[str, Any]:
    cases = {c["name"]: c for c in default_cases()}
    case = cases.get(case_name) or next(iter(cases.values()))
    vec = build_context(case["rob"], case["sq"], case["fetch_delta"])
    row_roles: List[str] = []
    n_rob, n_sq = len(case["rob"]), len(case["sq"])
    for i in range(S.CONTEXT_SIZE):
        if i < n_rob:
            row_roles.append("new" if i == 0 else "rob")
        elif i < n_rob + n_sq:
            row_roles.append("sq")
        else:
            row_roles.append("pad")
    return {
        "case": case["name"],
        "available_cases": list(cases.keys()),
        "rob_size": S.ROB_SIZE,
        "sq_size": S.SQ_SIZE,
        "context_size": S.CONTEXT_SIZE,
        "td_size": S.TD_SIZE,
        "vector": vec,
        "row_roles": row_roles,
        "runtime_updated_fields": list(S.RUNTIME_UPDATED_FIELDS),
        "features": [
            {"index": f["index"], "name": f["name"], "group": f["group"]}
            for f in _schema_payload()["record"]["fields"]
        ],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "SimNetContractUI/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter output
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        try:
            if parsed.path in ("/", "/index.html"):
                self._send_file(UI_DIR / "index.html", "text/html; charset=utf-8")
            elif parsed.path == "/api/overview":
                self._send_json(_schema_payload())
            elif parsed.path == "/api/parity":
                self._send_json(run_parity(include_sample=True))
            elif parsed.path == "/api/artifacts":
                dirs_q = qs.get("dirs", [""])[0]
                dirs = [d for d in dirs_q.split(",") if d.strip()] if dirs_q else None
                if dirs:
                    resolved = []
                    for d in dirs:
                        p = (ROOT / d).resolve() if not Path(d).is_absolute() else Path(d).resolve()
                        if ROOT not in p.parents and p != ROOT:
                            self._send_json({"error": f"path outside project root: {d}"}, 400)
                            return
                        resolved.append(p)
                    dirs = resolved
                self._send_json(scan_model_dirs(dirs))
            elif parsed.path == "/api/demo-context":
                case_name = qs.get("case", ["small_mixed"])[0]
                self._send_json(_demo_context_payload(case_name))
            elif parsed.path == "/api/validate":
                raw_path = qs.get("path", [""])[0]
                if not raw_path:
                    self._send_json({"error": "missing ?path="}, 400)
                    return
                p = (ROOT / raw_path).resolve() if not Path(raw_path).is_absolute() else Path(raw_path).resolve()
                if ROOT not in p.parents:
                    self._send_json({"error": "path outside project root"}, 400)
                    return
                self._send_json(validate_artifact(p))
            else:
                self._send_json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/parity/run", "/api/validate"):
            self._send_json({"error": "not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY:
                self._send_json({"error": "body too large"}, 413)
                return
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8") or "{}")
            if parsed.path == "/api/parity/run":
                ensure_extractor(force=bool(body.get("rebuild", False)))
                self._send_json(run_parity(include_sample=True))
            else:
                p = str(body.get("path", ""))
                if not p:
                    self._send_json({"error": "missing path"}, 400)
                    return
                resolved = (ROOT / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
                if ROOT not in resolved.parents:
                    self._send_json({"error": "path outside project root"}, 400)
                    return
                self._send_json(validate_artifact(resolved))
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, 500)


def create_server(host: str = "127.0.0.1", port: int = 8765, verbose: bool = False) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.verbose = verbose  # type: ignore[attr-defined]
    return httpd


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open browser")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    httpd = create_server(args.host, args.port, args.verbose)
    bound_port = httpd.server_address[1]
    url = f"http://{args.host}:{bound_port}/"
    print(f"SimNet contract UI: {url}")
    print("Press Ctrl+C to stop.")
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
