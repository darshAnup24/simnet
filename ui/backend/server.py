"""Live SimNet simulation backend.

Loads the real TorchScript latency model and the real preprocessed instruction
trace from the repository, then runs:
  1. ML latency prediction over instruction context windows
  2. A lightweight out-of-order ROB simulation using the predicted latencies

Everything runs on demand, so the React page can run a fresh simulation each click.
"""
import os
import time
import collections
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = "/home/madhav/Documents/codehemangstyle/simnet"
TRACE_PATH = os.path.join(ROOT, "sim_qq_GPU/557.xz_r.qq100m.tr.bin")
CONTEXT = 111
FEATURES = 50
TRACE_DIM = 50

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


def load_model(name):
    key = f"model:{name}"
    if key not in _cache:
        path = os.path.join(ROOT, MODELS[name])
        model = torch.jit._serialization.load(path)
        model.eval()
        _cache[key] = model
    return _cache[key]


def build_windows(trace, n):
    """Context window of the previous 110 instructions + the current one."""
    n = min(n, len(trace))
    out = np.empty((n, CONTEXT * FEATURES), dtype=np.float32)
    first = trace[0:1]
    for i in range(n):
        lo = max(0, i - CONTEXT + 1)
        w = trace[lo:i + 1]
        if len(w) < CONTEXT:
            w = np.vstack([np.repeat(first, CONTEXT - len(w), axis=0), w])
        out[i] = w.reshape(-1)
    return out


def simulate_rob(latencies, rob_size=94, fetch_width=3, retire_width=8):
    """Simple out-of-order ROB: fetch up to N/cycle, retire in order up to M/cycle."""
    rob = collections.deque()
    cycle = 0
    i = 0
    n = len(latencies)
    retire_events = []
    guard = n * 400 + 10000
    while (i < n or rob) and cycle < guard:
        fetched = 0
        while i < n and len(rob) < rob_size and fetched < fetch_width:
            rob.append((i, cycle + float(latencies[i])))
            i += 1
            fetched += 1
        retired = 0
        while rob and rob[0][1] <= cycle and retired < retire_width:
            idx, done = rob.popleft()
            retire_events.append({"id": idx + 1, "cycle": cycle, "latency": latencies[idx]})
            retired += 1
        cycle += 1
    return cycle, retire_events


class SimRequest(BaseModel):
    model: str = "CNN3_F"
    instructions: int = 400
    rob_size: int = 94
    fetch_width: int = 3
    retire_width: int = 8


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
    n = max(1, min(req.instructions, len(trace)))

    t0 = time.time()
    window = build_windows(trace, n)
    t_build = time.time()

    model = load_model(req.model)
    x = torch.from_numpy(window)
    with torch.no_grad():
        pred = model(x)
    t_infer = time.time()

    # output[0]=fetch latency, output[1]=completion latency, output[2]=store latency
    raw = pred[:, 1].detach().cpu().numpy().astype(np.float64)
    # The pretrained model can extrapolate outside its training range on this
    # trace, so clip completion latency to a valid pipeline range.
    LAT_CAP = 48.0
    lat = np.clip(raw, 6.0, LAT_CAP)

    t_lat = time.time()
    cycles, retire_events = simulate_rob(
        lat, req.rob_size, req.fetch_width, req.retire_width
    )
    t_sim = time.time()

    ipc = n / max(cycles, 1)
    p50 = float(np.percentile(lat, 50))
    p95 = float(np.percentile(lat, 95))

    # histogram
    counts, edges = np.histogram(lat, bins=16, range=(0, LAT_CAP))
    histogram = [
        {"bin": f"{edges[i]:.0f}–{edges[i+1]:.0f}", "count": int(counts[i])}
        for i in range(len(counts))
    ]

    # downsample latency timeline to <= 200 points
    step = max(1, n // 200)
    timeline = [
        {"id": i + 1, "latency": round(float(lat[i]), 1)} for i in range(0, n, step)
    ]

    return {
        "model": req.model,
        "trace": os.path.basename(TRACE_PATH),
        "instructions": n,
        "ipc": round(ipc, 3),
        "totalCycles": int(cycles),
        "avgLatency": round(float(lat.mean()), 2),
        "p50Latency": round(p50, 2),
        "p95Latency": round(p95, 2),
        "maxLatency": round(float(lat.max()), 2),
        "minLatency": round(float(lat.min()), 2),
        "latencyCap": LAT_CAP,
        "rawMin": round(float(raw.min()), 2),
        "rawMax": round(float(raw.max()), 2),
        "histogram": histogram,
        "timeline": timeline,
        "firstRetires": retire_events[:24],
        "timing": {
            "contextMs": round((t_build - t0) * 1000, 1),
            "inferenceMs": round((t_infer - t_build) * 1000, 1),
            "simulationMs": round((t_sim - t_lat) * 1000, 1),
        },
        "rob": {
            "size": req.rob_size,
            "fetchWidth": req.fetch_width,
            "retireWidth": req.retire_width,
        },
    }
