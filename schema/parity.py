"""Python<->C++ feature/context parity harness.

Compiles `schema/parity_extractor.cpp` against the generated schema header, feeds
deterministic fixtures to both implementations and compares the ML input vectors.
"""
from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import ROOT
from .context import InstructionRecord, build_context
from .generated import schema as S

EXTRACTOR_SRC = ROOT / "schema" / "parity_extractor.cpp"
EXTRACTOR_BIN = ROOT / "schema" / "generated" / "bin" / "parity_extractor"


def ensure_extractor(force: bool = False) -> Path:
    EXTRACTOR_BIN.parent.mkdir(parents=True, exist_ok=True)
    src_files = [EXTRACTOR_SRC, ROOT / "sim" / "simnet_schema.h"]
    if force or not EXTRACTOR_BIN.exists():
        stale = True
    else:
        stale = any(p.stat().st_mtime > EXTRACTOR_BIN.stat().st_mtime for p in src_files)
    if stale:
        cmd = [
            "g++",
            "-O2",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            str(EXTRACTOR_SRC),
            "-o",
            str(EXTRACTOR_BIN),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    return EXTRACTOR_BIN


def fixture_text(
    rob: Sequence[InstructionRecord],
    sq: Sequence[InstructionRecord],
    fetch_delta: float = 0.0,
) -> str:
    lines = [f"{len(rob)} {len(sq)} {fetch_delta}"]
    for rec in list(rob) + list(sq):
        lines.append(" ".join(format(v, ".9g") for v in rec.encode_vector()))
    return "\n".join(lines) + "\n"


def run_cpp(fixture: str) -> List[float]:
    binary = ensure_extractor()
    proc = subprocess.run(
        [str(binary)], input=fixture, text=True, capture_output=True, check=True
    )
    values = [float(x) for x in proc.stdout.strip().split()]
    if len(values) != S.ML_SIZE:
        raise RuntimeError(f"extractor returned {len(values)} values, expected {S.ML_SIZE}")
    return values


def compare_vectors(py: Sequence[float], cpp: Sequence[float]) -> Tuple[float, int]:
    if len(py) != len(cpp):
        raise ValueError(f"length mismatch: python={len(py)} cpp={len(cpp)}")
    max_diff = 0.0
    worst = 0
    for i, (a, b) in enumerate(zip(py, cpp)):
        d = abs(a - b)
        if d > max_diff:
            max_diff = d
            worst = i
    return max_diff, worst


def _make_record(rng: random.Random, new_inst: Optional[InstructionRecord] = None, is_new: bool = False) -> InstructionRecord:
    features = [float(rng.randint(0, 15)) for _ in range(S.TD_SIZE)]
    # Keep binary / count-like fields plausible; values stay integers for exact parity.
    features[S.IN_SQ] = 0.0
    if is_new and new_inst is None:
        pass
    pc = rng.randrange(0, 64) * 64
    is_addr = rng.randint(0, 1)
    line = rng.randrange(0, 64)
    addr = line * 64 + rng.choice([0, 8, 16])
    addr_end = addr + rng.choice([0, 4, 7])
    iwalk = [rng.choice([0, 0, 0x1000, 0x2000, 0x3000]) for _ in range(3)]
    dwalk = [rng.choice([0, 0, 0x4000, 0x5000, 0x6000]) for _ in range(3)]
    return InstructionRecord(
        features=features,
        pc=pc,
        is_addr=is_addr,
        addr=addr if is_addr else 0,
        addr_end=addr_end if is_addr else 0,
        iwalk_addr=iwalk,
        dwalk_addr=dwalk,
    )


def make_case(seed: int, n_rob: int, n_sq: int, fetch_delta: float) -> Dict:
    rng = random.Random(seed)
    new = _make_record(rng, is_new=True)
    # Bias older entries so conflict bits trigger.
    rob = []
    for i in range(n_rob - 1):
        rec = _make_record(rng)
        if i % 3 == 0:
            rec.pc = new.pc
        if i % 2 == 0:
            rec.is_addr = 1
            rec.addr = new.addr
            rec.addr_end = new.addr + 4
        if i % 4 == 0:
            rec.iwalk_addr = list(new.iwalk_addr)
            rec.dwalk_addr = list(new.dwalk_addr)
        rob.append(rec)
    rob.append(new)
    sq = []
    for i in range(n_sq):
        rec = _make_record(rng)
        rec.features[S.IN_SQ] = 1.0
        if i % 2 == 0:
            rec.pc = new.pc
            rec.dwalk_addr = list(new.dwalk_addr)
        sq.append(rec)
    return {"rob": rob, "sq": sq, "fetch_delta": fetch_delta}


def default_cases() -> List[Dict]:
    specs = [
        ("single_rob_no_sq", 1, 0, 0),
        ("small_mixed", 5, 3, 4),
        ("empty_sq_delta", 12, 0, 7),
        ("sq_only_context", 1, 17, 2),
        ("full_window", int(S.ROB_SIZE), int(S.SQ_SIZE), 3),
        ("conflict_heavy", 32, 9, 11),
    ]
    cases = []
    for i, (name, nr, ns, delta) in enumerate(specs):
        c = make_case(seed=1000 + i, n_rob=nr, n_sq=ns, fetch_delta=float(delta))
        c["name"] = name
        cases.append(c)
    return cases


def run_parity(include_sample: bool = False) -> Dict:
    results = []
    all_passed = True
    sample = None
    for case in default_cases():
        py = build_context(case["rob"], case["sq"], case["fetch_delta"])
        cpp = run_cpp(fixture_text(case["rob"], case["sq"], case["fetch_delta"]))
        max_diff, worst = compare_vectors(py, cpp)
        passed = max_diff <= 1e-6
        all_passed = all_passed and passed
        results.append(
            {
                "name": case["name"],
                "rob": len(case["rob"]),
                "sq": len(case["sq"]),
                "fetch_delta": case["fetch_delta"],
                "max_abs_diff": max_diff,
                "worst_index": worst,
                "passed": passed,
            }
        )
        if include_sample and sample is None:
            sample = {
                "vector_length": len(py),
                "non_zero_rows": sum(
                    1 for r in range(S.CONTEXT_SIZE) if any(py[r * S.TD_SIZE : (r + 1) * S.TD_SIZE])
                ),
                "preview": py[: S.TD_SIZE],
            }
    return {
        "passed": all_passed,
        "schema_version": S.SCHEMA_VERSION,
        "spec_hash": S.SPEC_HASH,
        "cases": results,
        "sample": sample,
    }


def main() -> int:
    res = run_parity(include_sample=True)
    for c in res["cases"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(
            f"[{status}] {c['name']}: rob={c['rob']} sq={c['sq']} "
            f"delta={c['fetch_delta']} max_abs_diff={c['max_abs_diff']:.3g}"
        )
    print("Parity:", "PASS" if res["passed"] else "FAIL")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
