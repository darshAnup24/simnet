import json, os, re, glob, statistics

ROOT = "/home/madhav/Documents/codehemangstyle/simnet"
UPLOAD = os.path.join(ROOT, "upload")
OUT = os.path.join(ROOT, "ui/src/data")

def parse_model(m):
    if m.startswith("true"): return "True"
    if m.startswith("CNN3"): return "CNN3"
    if m.startswith("CNN7"): return "CNN7"
    if m.startswith("CNN8"): return "CNN8"
    if m.startswith("E1DNet"): return "E1DNet"
    return "Other"

def read_ipc(path):
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try: vals.append(float(line))
            except ValueError: pass
    return vals

def downsample(vals, n=200):
    if len(vals) <= n: return vals
    step = len(vals) / n
    out = []
    for i in range(n):
        a = int(i * step); b = int((i + 1) * step)
        chunk = vals[a:b] or [vals[min(a, len(vals)-1)]]
        out.append(round(sum(chunk) / len(chunk), 2))
    return out

# group files
groups = {}  # (bench, isa, model) -> list of (path, mtime)
for path in glob.glob(os.path.join(UPLOAD, "*.ipc")):
    name = os.path.basename(path)
    m = re.match(r"(.+?)\.(qq|ac)100m\.tr_(.+)\.ipc$", name)
    if not m: continue
    bench, isa, rest = m.groups()
    if isa != "qq":  # keep one consistent trace flavour for comparison
        continue
    model = parse_model(rest)
    key = (bench, isa, model)
    groups.setdefault(key, []).append((path, os.path.getmtime(path)))

# choose one file per key: prefer "best", else latest
chosen = {}
for key, items in groups.items():
    best = [p for p, _ in items if "best" in os.path.basename(p)]
    pool = best if best else [p for p, _ in items]
    pool.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    chosen[key] = pool[0]

# organize by benchmark (qq isa primary; include all)
benchmarks = {}
for (bench, isa, model), path in chosen.items():
    vals = read_ipc(path)
    if not vals: continue
    b = benchmarks.setdefault(bench, {"isa": isa, "series": {}, "stats": {}})
    b["series"][model] = downsample(vals)
    b["stats"][model] = {
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "points": len(vals),
    }

# compute errors vs True where possible
for bench, b in benchmarks.items():
    true_vals = None
    tpath = chosen.get((bench, b["isa"], "True"))
    if tpath:
        true_vals = read_ipc(tpath)
    if true_vals:
        n = min(len(true_vals), 5000)
        for model in ["CNN3", "CNN7", "CNN8", "E1DNet"]:
            p = chosen.get((bench, b["isa"], model))
            if not p: continue
            vals = read_ipc(p)
            m = min(n, len(vals))
            err = sum(abs(vals[i]-true_vals[i]) for i in range(m)) / m
            denom = sum(abs(true_vals[i]) for i in range(m)) / m
            b["stats"].setdefault(model, {})["mae"] = round(err, 2)
            b["stats"][model]["mape"] = round(100*err/denom, 1) if denom else None

# dataset stats
bench_list = sorted(benchmarks.keys())
total_files = len(glob.glob(os.path.join(UPLOAD, "*.ipc")))

# trace viewer: real 554.roms_r trace
trace_rows = []
with open(os.path.join(ROOT, "pipeline/554.roms_r.1k.txt")) as f:
    for i, line in enumerate(f):
        if i >= 80: break
        parts = line.split()
        if len(parts) < 41: continue
        fetch, complete, store = int(parts[0]), int(parts[1]), int(parts[2])
        trace_rows.append({
            "id": i + 1,
            "fetch": fetch,
            "complete": complete,
            "store": store,
            "latency": complete - fetch,
            "rob": int(parts[18]) if len(parts) > 18 else 0,
            "pc": parts[30] if len(parts) > 30 else "",
        })

# project work stats: lines of code by area
AREAS = ["dp", "ml", "sim", "sim_q_GPU", "sim_qq_GPU", "sim_qq_GPU_dynamic", "cuda_inference", "pipeline", "an"]
EXTS = {".py", ".cpp", ".cu", ".cuh", ".h", ".sh", ".txt", ".cmake"}
work = []
total_loc = 0
total_files_scanned = 0
for area in AREAS:
    base = os.path.join(ROOT, area)
    if not os.path.isdir(base): continue
    loc = 0; fcount = 0
    for dirpath, _, files in os.walk(base):
        for fn in files:
            ext = os.path.splitext(fn)[1]
            if ext not in EXTS: continue
            fp = os.path.join(dirpath, fn)
            try:
                with open(fp, errors="ignore") as fh:
                    n = sum(1 for _ in fh)
            except Exception:
                continue
            loc += n; fcount += 1
    work.append({"area": area, "files": fcount, "loc": loc})
    total_loc += loc; total_files_scanned += fcount
work.sort(key=lambda x: x["loc"], reverse=True)

# real trace binary (sim_qq_GPU preprocessed input)
import numpy as _np
bin_path = os.path.join(ROOT, "sim_qq_GPU/557.xz_r.qq100m.tr.bin")
bin_meta = {}
col_means = []
if os.path.exists(bin_path):
    arr = _np.fromfile(bin_path, dtype=_np.float32)
    rows = arr.size // 10
    mat = arr[: rows * 10].reshape(rows, 10)
    bin_meta = {
        "name": "557.xz_r.qq100m.tr.bin",
        "bytes": os.path.getsize(bin_path),
        "instructions": int(rows),
        "features": 10,
        "sample": [[round(float(v), 2) for v in mat[i]] for i in range(min(12, rows))],
    }
    col_means = [round(float(mat[:, c].mean()), 2) for c in range(10)]

# list real artifact files on disk
real_files = []
for pat, kind in [("upload/*.ipc", "result"), ("sim_qq_GPU/*.bin", "trace")]:
    for p in sorted(glob.glob(os.path.join(ROOT, pat))):
        real_files.append({"name": os.path.basename(p), "kind": kind,
                           "bytes": os.path.getsize(p)})
for p in sorted(glob.glob(os.path.join(ROOT, "bak_models/*.pt"))):
    real_files.append({"name": os.path.basename(p), "kind": "model",
                       "bytes": os.path.getsize(p)})

os.makedirs(OUT, exist_ok=True)
data = {
    "benchmarks": benchmarks,
    "benchList": bench_list,
    "summary": {"benchmarks": len(bench_list), "resultFiles": total_files,
                "totalLoc": total_loc, "filesScanned": total_files_scanned},
    "work": work,
    "traceBin": {"meta": bin_meta, "colMeans": col_means},
    "realFiles": real_files,
    "trace": {"name": "554.roms_r (1k instructions)", "rows": trace_rows},
}
with open(os.path.join(OUT, "pipeline_data.json"), "w") as f:
    json.dump(data, f)

print("benchmarks:", len(bench_list))
print("result files:", total_files)
print("models per bench sample:", {k: list(v) for k, v in list(benchmarks.items())[:2]})
print("trace rows:", len(trace_rows))
