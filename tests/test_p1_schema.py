"""P1 contract tests: schema generation, Python<->C++ parity, metadata guard, UI APIs."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schema import load_raw_schema  # noqa: E402
from schema.artifacts import scan_model_dirs  # noqa: E402
from schema.context import InstructionRecord, build_context  # noqa: E402
from schema.generated import schema as S  # noqa: E402
from schema.meta import (  # noqa: E402
    build_metadata,
    sidecar_path,
    validate_artifact,
    validate_metadata,
    write_metadata,
)
from schema.parity import (  # noqa: E402
    compare_vectors,
    fixture_text,
    run_cpp,
    run_parity,
)


# ---------------------------------------------------------------------------
# Schema / generator
# ---------------------------------------------------------------------------
def test_generated_files_are_current():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "schema" / "generate.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Schema OK" in proc.stdout


def test_schema_invariants():
    raw = load_raw_schema()
    assert raw["schema"] == S.SCHEMA_NAME
    assert raw["version"] == S.SCHEMA_VERSION
    fields = raw["record"]["fields"]
    assert raw["record"]["td_size"] == S.TD_SIZE == 50
    assert len(fields) == S.TD_SIZE
    assert [f["index"] for f in fields] == list(range(S.TD_SIZE))
    assert len({f["name"] for f in fields}) == S.TD_SIZE

    ctx = raw["context"]
    assert ctx["rob_size"] == S.ROB_SIZE == 94
    assert ctx["sq_size"] == S.SQ_SIZE == 17
    assert ctx["context_size"] == ctx["rob_size"] + ctx["sq_size"] == S.CONTEXT_SIZE == 111
    assert ctx["ml_size"] == ctx["context_size"] * S.TD_SIZE == S.ML_SIZE == 5550
    assert ctx["input_length"] == S.INPUT_LENGTH == S.CONTEXT_SIZE

    labels = raw["labels"]
    assert labels["num_classes"] == S.NUM_CLASSES == 10
    assert labels["min_complete_lat"] == S.MIN_COMPLETE_LAT == 6
    assert labels["min_store_lat"] == S.MIN_STORE_LAT == 10
    assert tuple(labels["latency_outputs"]) == S.LATENCY_OUTPUTS == ("fetch", "complete", "store")

    by_name = {f["name"]: f["index"] for f in fields}
    for bit_name, bit_index in raw["special_bits"].items():
        assert S.SPECIAL_BITS[bit_name] == bit_index
    assert by_name["in_sq"] == 4
    assert by_name["is_atomic"] == 13
    assert by_name["is_store_conditional"] == 14
    for idx in raw["runtime_updated_fields"]:
        assert idx in tuple(S.RUNTIME_UPDATED_FIELDS)


def test_generated_cpp_header_matches_python():
    header = (ROOT / "sim" / "simnet_schema.h").read_text()
    assert "SIMNET_SCHEMA_H" in header
    assert S.SPEC_HASH in header
    assert f"kSchemaVersion = {S.SCHEMA_VERSION}" in header
    assert f"kTdSize = {S.TD_SIZE}" in header
    assert f"kContextSize = {S.CONTEXT_SIZE}" in header
    assert f"kMlSize = {S.ML_SIZE}" in header
    for name in ("FETCH_LATENCY", "COMPLETE_LATENCY", "STORE_LATENCY", "DWRITEBACK_2"):
        assert name in header


def test_one_canonical_spec_hash():
    from schema.generate import spec_hash

    assert spec_hash(load_raw_schema()) == S.SPEC_HASH
    meta = build_metadata(ROOT / "README.md", model_sha256="0" * 64)
    assert meta["feature_spec_hash"] == S.SPEC_HASH


# ---------------------------------------------------------------------------
# Context reference implementation
# ---------------------------------------------------------------------------
def _rec(features=None, **kwargs):
    f = [0.0] * S.TD_SIZE
    if features:
        for k, v in features.items():
            f[S.FIELD_INDEX[k]] = float(v)
    return InstructionRecord(features=f, **kwargs)


def test_context_layout_and_fetch_delta():
    old1 = _rec({"fetch_latency": 5}, pc=0x1000)
    old2 = _rec({"fetch_latency": 7}, pc=0x2000)
    new = _rec({"fetch_latency": 1}, pc=0x3000)
    sq = _rec({"fetch_latency": 9, "in_sq": 1}, pc=0x4000)
    vec = build_context([old1, old2, new], [sq], fetch_delta=3)
    assert len(vec) == S.ML_SIZE

    def row(i):
        return vec[i * S.TD_SIZE : (i + 1) * S.TD_SIZE]

    # slot 0 is the new instruction, unchanged by fetch_delta
    assert row(0)[S.FETCH_LATENCY] == 1
    # older ROB entries newest -> oldest get fetch delta
    assert row(1)[S.FETCH_LATENCY] == 7 + 3
    assert row(2)[S.FETCH_LATENCY] == 5 + 3
    # SQ next, also receives fetch delta
    assert row(3)[S.FETCH_LATENCY] == 9 + 3
    assert row(3)[S.IN_SQ] == 1
    # rest is zero padded
    for i in range(4, S.CONTEXT_SIZE):
        assert all(v == 0.0 for v in row(i))
    # inputs are not mutated
    assert old2.features[S.FETCH_LATENCY] == 7
    assert sq.features[S.FETCH_LATENCY] == 9


def test_context_runtime_conflict_bits():
    new = _rec(
        {"fetch_latency": 1},
        pc=0x1000,
        is_addr=1,
        addr=0x2040,
        addr_end=0x2050,
        iwalk_addr=[0x1000, 0x2000, 0],
        dwalk_addr=[0x3000, 0x4000, 0],
    )
    same = _rec({}, pc=0x1000)
    same.is_addr = 1
    same.addr = 0x2040
    same.addr_end = 0x2044
    same.iwalk_addr = [0x1000, 0, 0x9000]
    same.dwalk_addr = [0x3000, 0, 0x5000]
    diff = _rec({}, pc=0x8000, is_addr=0, addr=0x9000, addr_end=0x9010)
    # ROB is oldest -> newest; older entries are emitted newest -> oldest.
    vec = build_context([diff, same, new], [], fetch_delta=0)

    def field(row, name):
        return vec[row * S.TD_SIZE + S.FIELD_INDEX[name]]

    # row 1 = same (older ROB, newest first), row 2 = diff
    assert field(1, "icache_line_conflict") == 1
    assert field(1, "icache_page_conflict") == 1
    assert field(1, "dcache_addr_conflict") == 1
    assert field(1, "dcache_line_conflict") == 1
    assert field(1, "dcache_page_conflict") == 1
    assert field(2, "icache_line_conflict") == 0
    assert field(2, "dcache_addr_conflict") == 0
    assert field(2, "dcache_line_conflict") == 0
    assert field(2, "dcache_page_conflict") == 0

    # Non-memory new instruction clears data conflict bits even for overlapping old addresses.
    new2 = new.copy()
    new2.is_addr = 0
    vec2 = build_context([same, new2], [], fetch_delta=0)
    row1 = vec2[S.TD_SIZE : 2 * S.TD_SIZE]
    assert row1[S.DCACHE_ADDR_CONFLICT] == 0
    assert row1[S.DCACHE_LINE_CONFLICT] == 0
    assert row1[S.DCACHE_PAGE_CONFLICT] == 0


def test_context_size_limits():
    too_many_rob = [_rec() for _ in range(S.ROB_SIZE + 1)]
    with pytest.raises(ValueError):
        build_context(too_many_rob, [])
    too_many_sq = [_rec() for _ in range(S.SQ_SIZE + 1)]
    with pytest.raises(ValueError):
        build_context([_rec()], too_many_sq)


# ---------------------------------------------------------------------------
# Python <-> C++ parity
# ---------------------------------------------------------------------------
def test_parity_default_suite():
    result = run_parity(include_sample=True)
    assert result["passed"], result
    assert result["spec_hash"] == S.SPEC_HASH
    assert len(result["cases"]) >= 6
    for case in result["cases"]:
        assert case["passed"]
        assert case["max_abs_diff"] <= 1e-6
    assert result["sample"]["vector_length"] == S.ML_SIZE


def test_parity_empty_and_fractional_edges():
    # Empty ROB -> all zeros in both implementations.
    assert build_context([], []) == [0.0] * S.ML_SIZE
    assert run_cpp(fixture_text([], [], 0.0)) == [0.0] * S.ML_SIZE

    new = _rec({"fetch_latency": 2, "in_sq": 0}, pc=0x40, is_addr=1, addr=0x100, addr_end=0x110)
    new.iwalk_addr = [0x1000, 0x2000, 0x3000]
    new.dwalk_addr = [0x4000, 0x5000, 0x6000]
    old = _rec({"fetch_latency": 4}, pc=0x40, is_addr=1, addr=0x108, addr_end=0x120)
    old.iwalk_addr = [0x1000, 0x2000, 0]
    old.dwalk_addr = [0x4000, 0x9000, 0x6000]
    sq = _rec({"fetch_latency": 6, "in_sq": 1}, pc=0x80, is_addr=0)
    py = build_context([old, new], [sq], fetch_delta=1.5)
    cpp = run_cpp(fixture_text([old, new], [sq], 1.5))
    diff, worst = compare_vectors(py, cpp)
    assert diff <= 1e-6, f"worst idx {worst}: {py[worst]} vs {cpp[worst]}"

    # Full window (94 + 17 = 111 rows) fits exactly.
    rob = [_rec({"fetch_latency": i}) for i in range(S.ROB_SIZE)]
    sqs = [_rec({"fetch_latency": i, "in_sq": 1}) for i in range(S.SQ_SIZE)]
    py = build_context(rob, sqs, fetch_delta=2.0)
    cpp = run_cpp(fixture_text(rob, sqs, 2.0))
    assert compare_vectors(py, cpp)[0] <= 1e-6


def test_compare_vectors_reports_difference():
    diff, worst = compare_vectors([1.0, 2.0, 3.0], [1.0, 2.5, 3.0])
    assert diff == pytest.approx(0.5)
    assert worst == 1


# ---------------------------------------------------------------------------
# Metadata sidecars
# ---------------------------------------------------------------------------
def _dummy_model(path: Path, data: bytes = b"fake-model-bytes") -> Path:
    path.write_bytes(data)
    return path


def test_metadata_write_and_validate(tmp_path):
    model = _dummy_model(tmp_path / "model.pt")
    sc = write_metadata(model, task="regression", framework="torchscript")
    assert sc == sidecar_path(model)
    assert sc.exists()
    meta = json.loads(sc.read_text())
    assert meta["feature_schema_version"] == S.SCHEMA_VERSION
    assert meta["feature_spec_hash"] == S.SPEC_HASH
    assert meta["record_size"] == 50
    assert meta["context_size"] == 111
    assert meta["input_shape"] == [1, 5550]
    assert meta["input_length"] == 5550
    assert meta["num_classes"] == 10
    assert meta["min_complete_lat"] == 6
    assert meta["min_store_lat"] == 10
    assert meta["latency_table"]["complete"][:3] == [6, 7, 8]
    assert validate_metadata(meta, model)["valid"] is True
    artifact = validate_artifact(model)
    assert artifact["valid"] is True
    assert artifact["model_sha256_verified"] is True


def test_metadata_rejects_mismatches(tmp_path):
    model = _dummy_model(tmp_path / "model.pt")
    write_metadata(model, task="regression", framework="torchscript")
    meta = json.loads(sidecar_path(model).read_text())

    for key, value in [
        ("feature_spec_hash", "0" * 64),
        ("feature_schema_version", S.SCHEMA_VERSION + 1),
        ("record_size", 49),
        ("context_size", 110),
        ("input_shape", [1, 5549]),
        ("input_length", 5549),
        ("num_classes", 9),
        ("min_complete_lat", 5),
        ("min_store_lat", 9),
        ("meta_schema", "wrong"),
        ("task", "bogus"),
        ("framework", "bogus"),
    ]:
        tampered = dict(meta)
        tampered[key] = value
        res = validate_metadata(tampered, model)
        assert res["valid"] is False, key
        assert res["errors"], key

    missing = {k: v for k, v in meta.items() if k != "feature_spec_hash"}
    assert validate_metadata(missing, model)["valid"] is False

    # Corrupting the model after metadata was written breaks the hash check.
    model.write_bytes(b"tampered-model-bytes")
    res = validate_artifact(model)
    assert res["valid"] is False
    assert any("model_sha256 mismatch" in e for e in res["errors"])


def test_metadata_missing_sidecar_and_cli(tmp_path):
    model = _dummy_model(tmp_path / "lonely.pt")
    res = validate_artifact(model)
    assert res["valid"] is False
    assert res["sidecar_exists"] is False
    assert any("missing sidecar" in e for e in res["errors"])

    # CLI write + validate success path.
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    p_write = subprocess.run(
        [sys.executable, str(ROOT / "ml" / "simnet_meta.py"), "write", str(model), "--task", "combined"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert p_write.returncode == 0, p_write.stderr
    p_val = subprocess.run(
        [sys.executable, str(ROOT / "ml" / "simnet_meta.py"), "validate", str(model)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert p_val.returncode == 0, p_val.stdout + p_val.stderr
    assert "PASS" in p_val.stdout

    # Tamper then CLI must fail.
    model.write_bytes(b"changed")
    p_bad = subprocess.run(
        [sys.executable, str(ROOT / "ml" / "simnet_meta.py"), "validate", str(model)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert p_bad.returncode == 1
    assert "FAIL" in p_bad.stdout


def test_artifact_scan(tmp_path):
    good = _dummy_model(tmp_path / "good.pt")
    write_metadata(good)
    bad = _dummy_model(tmp_path / "bad.pt")
    write_metadata(bad)
    bad_meta = json.loads(sidecar_path(bad).read_text())
    bad_meta["feature_spec_hash"] = "0" * 64
    sidecar_path(bad).write_text(json.dumps(bad_meta))
    _dummy_model(tmp_path / "nosidecar.pt")
    # orphan sidecar with no matching model
    (tmp_path / "ghost.pt.meta.json").write_text("{}")
    report = scan_model_dirs([tmp_path])
    assert report["total"] == 3
    assert report["valid"] == 1
    assert report["missing_sidecar"] == 1
    by_name = {Path(a["model_path"]).name: a for a in report["artifacts"]}
    assert by_name["good.pt"]["valid"] is True
    assert by_name["bad.pt"]["valid"] is False
    assert by_name["nosidecar.pt"]["sidecar_exists"] is False
    assert any(p.endswith("ghost.pt.meta.json") for p in report["orphan_sidecars"])


# ---------------------------------------------------------------------------
# C++ metadata guard (same header the simulator uses)
# ---------------------------------------------------------------------------
CPP_DRIVER = r"""
#include <iostream>
#include "simnet_meta.h"

int main(int argc, char **argv) {
  if (argc < 2) return 2;
  auto res = simnet_meta::validate_model_metadata(argv[1]);
  if (res.ok) {
    std::cout << (res.legacy_allowed ? "LEGACY_OK" : "OK") << "\n";
    return 0;
  }
  std::cout << "REFUSED\n";
  for (const auto &e : res.errors) std::cout << e << "\n";
  return 1;
}
"""


@pytest.fixture(scope="module")
def meta_guard_bin(tmp_path_factory):
    build_dir = tmp_path_factory.mktemp("meta_guard")
    src = build_dir / "driver.cpp"
    src.write_text(CPP_DRIVER)
    exe = build_dir / "driver"
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-I",
        str(ROOT / "sim"),
        str(src),
        "-o",
        str(exe),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return exe


def test_cpp_guard_accepts_valid_and_refuses_invalid(meta_guard_bin, tmp_path):
    model = _dummy_model(tmp_path / "model.pt")
    write_metadata(model)

    env = dict(os.environ)
    env.pop("SIMNET_ALLOW_LEGACY_MODELS", None)

    ok = subprocess.run([str(meta_guard_bin), str(model)], capture_output=True, text=True, env=env)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "OK" in ok.stdout

    # Tamper feature spec hash in sidecar.
    sc = sidecar_path(model)
    original = sc.read_text()
    meta = json.loads(original)
    meta["feature_spec_hash"] = "f" * 64
    sc.write_text(json.dumps(meta))
    bad = subprocess.run([str(meta_guard_bin), str(model)], capture_output=True, text=True, env=env)
    assert bad.returncode == 1
    assert "REFUSED" in bad.stdout
    assert "feature_spec_hash mismatch" in bad.stdout

    # Tamper model bytes -> sha mismatch.
    sc.write_text(original)
    model.write_bytes(b"corrupted")
    bad_sha = subprocess.run([str(meta_guard_bin), str(model)], capture_output=True, text=True, env=env)
    assert bad_sha.returncode == 1
    assert "model_sha256 mismatch" in bad_sha.stdout

    # Missing sidecar: refused by default, allowed only with legacy env.
    bare = _dummy_model(tmp_path / "bare.pt")
    missing = subprocess.run([str(meta_guard_bin), str(bare)], capture_output=True, text=True, env=env)
    assert missing.returncode == 1
    assert "missing sidecar" in missing.stdout
    env_legacy = dict(env)
    env_legacy["SIMNET_ALLOW_LEGACY_MODELS"] = "1"
    legacy = subprocess.run([str(meta_guard_bin), str(bare)], capture_output=True, text=True, env=env_legacy)
    assert legacy.returncode == 0
    assert "LEGACY_OK" in legacy.stdout


def test_simulator_sources_wire_metadata_guard():
    for rel in ("sim/simulator_qq.cpp", "sim/simulator_qq_pa.cpp"):
        src = (ROOT / rel).read_text()
        assert 'simnet_meta.h' in src
        assert "enforce_model_metadata" in src
        assert "static_assert" in src
    # Validation happens before loading the TorchScript module.
    src = (ROOT / "sim" / "simulator_qq.cpp").read_text()
    assert src.index("enforce_model_metadata(argv[3]") < src.index("torch::jit::load(argv[3])")


def test_converters_write_metadata_sidecar():
    for rel in ("ml/convert.py", "ml/convert_single.py"):
        src = (ROOT / rel).read_text()
        assert "write_metadata" in src
        assert "simnet_meta" in src


# ---------------------------------------------------------------------------
# UI server / API smoke tests
# ---------------------------------------------------------------------------
@pytest.fixture()
def ui_server():
    from schema.ui.server import create_server

    httpd = create_server("127.0.0.1", 0)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def _get_json(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("application/json")
        return json.loads(resp.read().decode("utf-8"))


def test_ui_serves_html_and_apis(ui_server):
    with urllib.request.urlopen(ui_server + "/", timeout=10) as resp:
        html = resp.read().decode("utf-8")
        assert resp.status == 200
        assert "SimNet" in html
        assert "Feature Schema" in html
        assert "fetch(" in html

    overview = _get_json(ui_server + "/api/overview")
    assert overview["version"] == S.SCHEMA_VERSION
    assert overview["spec_hash"] == S.SPEC_HASH
    assert len(overview["record"]["fields"]) == S.TD_SIZE
    assert overview["context"]["context_size"] == S.CONTEXT_SIZE
    assert overview["generated"]["python_exists"] is True
    assert overview["generated"]["cpp_exists"] is True

    demo = _get_json(ui_server + "/api/demo-context?case=small_mixed")
    assert demo["td_size"] == S.TD_SIZE
    assert demo["context_size"] == S.CONTEXT_SIZE
    assert len(demo["vector"]) == S.ML_SIZE
    assert len(demo["row_roles"]) == S.CONTEXT_SIZE
    assert demo["row_roles"][0] == "new"
    assert demo["row_roles"][-1] == "pad"

    parity = _get_json(ui_server + "/api/parity")
    assert parity["passed"] is True
    assert len(parity["cases"]) >= 6

    artifacts = _get_json(ui_server + "/api/artifacts?dirs=schema/generated")
    assert artifacts["total"] == 0
    assert artifacts["dirs"]


def test_ui_rejects_bad_paths_and_handles_post(ui_server):
    # Path traversal attempts must be rejected.
    for path in ("/api/validate?path=../../etc/passwd", "/api/validate?path=/etc/passwd"):
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(ui_server + path, timeout=10)
        assert excinfo.value.code in (400, 500)

    req = urllib.request.Request(
        ui_server + "/api/parity/run",
        data=json.dumps({"rebuild": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    assert payload["passed"] is True
