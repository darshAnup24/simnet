"""Live SimNet simulation backend.

Loads the real TorchScript latency model and the real preprocessed instruction
trace from the repository, then runs:
  1. ML latency prediction over instruction context windows
  2. A lightweight out-of-order ROB simulation using the predicted latencies

Everything runs on demand, so the React page can run a fresh simulation each click.
"""
import os
import time
import math
import collections
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT = "/home/madhav/Documents/codehemangstyle/simnet"
TRACE_PATH = os.path.join(ROOT, "sim_qq_GPU/557.xz_r.qq100m.tr.bin")
CONTEXT = 111
FEATURES = 50
TRACE_DIM = 50
AUX_TRACE_DIM = 10
ROB_SIZE = 94
SQ_SIZE = 17
MIN_COMPLETE_LATENCY = 6
MIN_STORE_LATENCY = 10

MODELS = {
    "CNN3_F": "bak_models/CNN3_F_3_2_128_2_1_2_256_2_0_2_256_2_0_1_040821_best.pt",
    "CNN5_F": "bak_models/CNN5_F_3_2_192_2_1_2_384_2_0_2_384_2_0_2_040821_best.pt",
    "CNN7_F": "bak_models/CNN7_F_3_2_256_2_1_2_512_2_0_2_512_2_0_2_040521_best.pt",
    "E1DNet": "bak_models/E1DNet_from_input__e1d_b0__bargs___r1_k2_040421_best.pt",
}

app = FastAPI(title="SimNet Live Simulator")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_cache = {}


def load_trace():
    if "trace" not in _cache:
        arr = np.fromfile(TRACE_PATH, dtype=np.float32)
        _cache["trace"] = arr.reshape(-1, TRACE_DIM)
    return _cache["trace"]


def load_aux_trace():
    if "aux_trace" not in _cache:
        path = os.path.join(ROOT, "sim_qq_GPU/557.xz_r.qq100m.tra.bin")
        arr = np.fromfile(path, dtype=np.uint64)
        _cache["aux_trace"] = arr.reshape(-1, AUX_TRACE_DIM)
    return _cache["aux_trace"]


def load_model(name):
    key = f"model:{name}"
    if key not in _cache:
        path = os.path.join(ROOT, MODELS[name])
        model = torch.jit._serialization.load(path)
        model.eval()
        _cache[key] = model
    return _cache[key]


def round_cycles(value):
    """Match C++ std::round, including negative model outputs."""
    if value >= 0:
        return math.floor(value + 0.5)
    return math.ceil(value - 0.5)


def update_conflict_features(previous, current):
    previous_data = previous["features"]
    previous_data[33] = float(previous["pc"] == current["pc"])

    iwalk_conflicts = sum(
        old != 0 and old == new
        for old, new in zip(previous["iwalk"], current["iwalk"])
    )
    previous_data[37] = float(iwalk_conflicts)

    previous_data[41] = float(
        current["is_addr"]
        and previous["is_addr"]
        and current["addr_end"] >= previous["addr"]
        and current["addr"] <= previous["addr_end"]
    )
    previous_data[42] = float(
        current["is_addr"]
        and previous["is_addr"]
        and (current["addr"] >> 6) == (previous["addr"] >> 6)
    )

    dwalk_conflicts = 0
    if current["is_addr"] and previous["is_addr"]:
        dwalk_conflicts = sum(
            old != 0 and old == new
            for old, new in zip(previous["dwalk"], current["dwalk"])
        )
    previous_data[46] = float(dwalk_conflicts)


def make_context(rob, sq, current):
    context = np.zeros((CONTEXT, FEATURES), dtype=np.float32)
    context[0] = current["features"]
    offset = 1
    for inst in reversed(rob[:-1]):
        update_conflict_features(inst, current)
        context[offset] = inst["features"]
        offset += 1
    for inst in reversed(sq):
        if offset == CONTEXT:
            break
        update_conflict_features(inst, current)
        context[offset] = inst["features"]
        offset += 1
    return context.reshape(1, CONTEXT * FEATURES)


def latency_error_metrics(predicted, actual):
    errors = predicted - actual
    absolute_errors = np.abs(errors)
    nonzero_actual = actual != 0
    mape = (
        float(np.mean(absolute_errors[nonzero_actual] / np.abs(actual[nonzero_actual])) * 100)
        if np.any(nonzero_actual)
        else None
    )
    return {
        "maeCycles": round(float(absolute_errors.mean()), 2),
        "rmseCycles": round(float(np.sqrt(np.mean(errors ** 2))), 2),
        "mapePct": round(mape, 2) if mape is not None else None,
        "withinOneCyclePct": round(float(np.mean(absolute_errors <= 1) * 100), 2),
    }


class SimRequest(BaseModel):
    model: str = "E1DNet"
    instructions: int = Field(default=400, ge=1, le=1000)
    rob_size: int = Field(default=ROB_SIZE, ge=16, le=ROB_SIZE)
    fetch_width: int = Field(default=3, ge=1, le=8)
    retire_width: int = Field(default=8, ge=1, le=8)


@app.get("/api/health")
def health():
    return {"ok": True, "trace": os.path.basename(TRACE_PATH)}


@app.get("/api/models")
def models():
    return {
        "models": [
            {"id": k, "file": os.path.basename(v)} for k, v in MODELS.items()
        ],
        "trace": {
            "name": os.path.basename(TRACE_PATH),
            "instructions": int(len(load_trace())),
            "features": FEATURES,
            "bytes": os.path.getsize(TRACE_PATH),
        },
    }


@app.post("/api/simulate")
def simulate(req: SimRequest):
    if req.model not in MODELS:
        return {"error": f"unknown model {req.model}"}
    trace = load_trace()
    aux_trace = load_aux_trace()
    if len(aux_trace) != len(trace):
        raise ValueError("Instruction and auxiliary trace lengths do not match.")
    n = min(req.instructions, len(trace))
    model = load_model(req.model)
    rob = []
    sq = collections.deque()
    comparisons = []
    retire_events = []
    cycle = 0
    next_fetch_tick = 0
    last_fetch_tick = 0
    instruction_idx = 0
    total_start = time.perf_counter()
    context_seconds = 0.0
    inference_seconds = 0.0
    guard = n * 1000 + 10000
    iterations = 0

    while instruction_idx < n or rob:
        iterations += 1
        if iterations > guard:
            raise RuntimeError("Simulation exceeded its cycle guard.")

        while sq and sq[0]["store_tick"] <= cycle:
            sq.popleft()
        retired = 0
        while rob and rob[0]["complete_tick"] <= cycle and retired < req.retire_width:
            head = rob[0]
            is_store = bool(
                head["features"][4] or head["features"][13] or head["features"][14]
            )
            if is_store and len(sq) >= SQ_SIZE:
                break
            rob.pop(0)
            if is_store:
                sq.append(head)
            retire_events.append({
                "id": head["id"],
                "cycle": cycle,
                "latency": head["simulation_latency"],
            })
            retired += 1

        fetched = 0
        fetch_latency = 0
        while (
            instruction_idx < n
            and cycle >= next_fetch_tick
            and len(rob) < req.rob_size
            and fetched < req.fetch_width
        ):
            if cycle != last_fetch_tick:
                fetch_delta = cycle - last_fetch_tick
                for inst in rob:
                    inst["features"][0] += fetch_delta
                for inst in sq:
                    inst["features"][0] += fetch_delta

            row = trace[instruction_idx]
            aux = aux_trace[instruction_idx]
            features = row.copy()
            features[:3] = 0
            current = {
                "id": instruction_idx + 1,
                "features": features,
                "complete_tick": 0,
                "store_tick": 0,
                "pc": int(aux[0]) & ~0x3F,
                "is_addr": bool(aux[1]),
                "addr": int(aux[2]),
                "addr_end": int(aux[3]),
                "iwalk": aux[4:7],
                "dwalk": aux[7:10],
                "simulation_latency": 0,
            }
            rob.append(current)

            context_start = time.perf_counter()
            model_input = make_context(rob, sq, current)
            context_seconds += time.perf_counter() - context_start

            infer_start = time.perf_counter()
            with torch.no_grad():
                output = model(torch.from_numpy(model_input))
            inference_seconds += time.perf_counter() - infer_start
            prediction = output[0].detach().cpu().numpy().astype(np.float64)
            if prediction.shape[0] < 3 or not np.isfinite(prediction[:3]).all():
                raise RuntimeError(f"Model {req.model} returned invalid latency predictions.")

            raw_fetch = float(prediction[0])
            raw_complete = float(prediction[1])
            raw_store = float(prediction[2])
            fetch_latency = max(0, round_cycles(raw_fetch))
            complete_latency = max(MIN_COMPLETE_LATENCY, round_cycles(raw_complete))
            is_store = bool(features[4] or features[13] or features[14])
            store_latency = (
                max(MIN_STORE_LATENCY, round_cycles(raw_store)) if is_store else 0
            )
            current["features"][0] = -fetch_latency
            current["features"][1] = complete_latency
            current["features"][2] = store_latency
            current["complete_tick"] = cycle + fetch_latency + complete_latency + 1
            current["store_tick"] = cycle + fetch_latency + store_latency
            current["simulation_latency"] = complete_latency

            actual = float(row[1])
            comparisons.append({
                "id": instruction_idx + 1,
                "predictedLatency": raw_complete,
                "actualLatency": actual,
                "errorCycles": raw_complete - actual,
                "absoluteErrorPct": (
                    abs(raw_complete - actual) / abs(actual) * 100 if actual != 0 else None
                ),
                "simulationLatency": complete_latency,
            })

            instruction_idx += 1
            fetched += 1
            last_fetch_tick = cycle
            if fetch_latency:
                next_fetch_tick = cycle + fetch_latency
                break

        if not rob and instruction_idx >= n:
            break

        if fetch_latency:
            next_commit_tick = max(rob[0]["complete_tick"], cycle + 1)
            cycle = min(next_commit_tick, next_fetch_tick)
        elif cycle < next_fetch_tick:
            next_commit_tick = max(rob[0]["complete_tick"], cycle + 1)
            cycle = min(next_commit_tick, next_fetch_tick)
        elif len(rob) >= req.rob_size:
            cycle = max(rob[0]["complete_tick"], cycle + 1)
        elif instruction_idx >= n:
            cycle = max(rob[0]["complete_tick"], cycle + 1)
        elif fetched >= req.fetch_width:
            next_fetch_tick = cycle + 1
            cycle += 1

    total_seconds = time.perf_counter() - total_start
    raw = np.asarray([row["predictedLatency"] for row in comparisons], dtype=np.float64)
    actual = np.asarray([row["actualLatency"] for row in comparisons], dtype=np.float64)
    lat = np.asarray([row["simulationLatency"] for row in comparisons], dtype=np.float64)
    histogram_max = max(48.0, math.ceil(float(lat.max()) / 12) * 12)

    ipc = n / max(cycle, 1)
    p50 = float(np.percentile(lat, 50))
    p95 = float(np.percentile(lat, 95))
    error_metrics = latency_error_metrics(raw, actual)
    simulation_error_metrics = latency_error_metrics(lat, actual)

    counts, edges = np.histogram(lat, bins=16, range=(0, histogram_max))
    histogram = [
        {"bin": f"{edges[i]:.0f}–{edges[i+1]:.0f}", "count": int(counts[i])}
        for i in range(len(counts))
    ]

    # downsample latency timeline to <= 200 points
    step = max(1, n // 200)
    timeline = [
        {
            "id": row["id"],
            "predictedLatency": round(row["predictedLatency"], 2),
            "actualLatency": round(row["actualLatency"], 2),
        }
        for i, row in enumerate(comparisons)
        if i % step == 0
    ]

    return {
        "model": req.model,
        "trace": os.path.basename(TRACE_PATH),
        "instructions": n,
        "ipc": round(ipc, 3),
        "totalCycles": int(cycle),
        "avgLatency": round(float(lat.mean()), 2),
        "p50Latency": round(p50, 2),
        "p95Latency": round(p95, 2),
        "maxLatency": round(float(lat.max()), 2),
        "minLatency": round(float(lat.min()), 2),
        "histogramMax": histogram_max,
        "rawMin": round(float(raw.min()), 2),
        "rawMax": round(float(raw.max()), 2),
        "errorMetrics": error_metrics,
        "simulationErrorMetrics": simulation_error_metrics,
        "comparisons": [
            {
                **row,
                "predictedLatency": round(row["predictedLatency"], 2),
                "actualLatency": round(row["actualLatency"], 2),
                "errorCycles": round(row["errorCycles"], 2),
                "absoluteErrorPct": (
                    round(row["absoluteErrorPct"], 2)
                    if row["absoluteErrorPct"] is not None
                    else None
                ),
            }
            for row in comparisons
        ],
        "histogram": histogram,
        "timeline": timeline,
        "firstRetires": retire_events[:24],
        "timing": {
            "contextMs": round(context_seconds * 1000, 1),
            "inferenceMs": round(inference_seconds * 1000, 1),
            "simulationMs": round(max(total_seconds - context_seconds - inference_seconds, 0) * 1000, 1),
        },
        "rob": {
            "size": req.rob_size,
            "fetchWidth": req.fetch_width,
            "retireWidth": req.retire_width,
        },
    }
