# SimNet React Demo

A frontend-only showcase of the SimNet ML computer-architecture simulator. Every chart
is generated from real artifacts already in this repository:

- `upload/*.ipc` — 115 real simulation result files (ground truth + CNN3 / CNN7 / CNN8 / E1DNet)
- `sim_qq_GPU/557.xz_r.qq100m.tr.bin` — a real 5,000-instruction GPU-simulator trace
- `bak_models/*.pt` — real trained TorchScript latency predictors
- Source tree — real file / line counts per module

## Run

The live simulation needs the Python backend (loads the TorchScript model with PyTorch).

```bash
# terminal 1 — live simulation backend (port 8899)
cd ui/backend
python3 -m uvicorn server:app --host 0.0.0.0 --port 8899

# terminal 2 — React frontend (port 5174)
cd ui
npm install
npm run dev
```

Then open http://localhost:5174/

### Live simulation

The **Live run** section calls `POST /api/simulate`, which:
1. reads the real `sim_qq_GPU/557.xz_r.qq100m.tr.bin` trace (1,000 instructions × 50 features),
2. builds 111-instruction context windows,
3. runs the selected TorchScript model (CNN3_F / CNN5_F / CNN7_F / E1DNet),
4. simulates a fetch(3)/ROB(94)/retire(8) pipeline with the predicted completion latencies,
5. returns IPC, cycle count, latency distribution, and the first retire events.

The lower latency clamp (6 cycles) matches SimNet's `MIN_COMP_LAT`; results are computed fresh on every click.

## Regenerate the data

The JSON in `src/data/pipeline_data.json` is produced from the real repo files:

```bash
python3 scripts/gen_data.py
```

It:
1. Parses every `upload/*.ipc` file (10,000 IPC points each) and downsamples to 200 chart buckets.
2. Computes per-model MAPE against the ground-truth IPC series.
3. Parses the real `.bin` trace and lists real files on disk.
4. Counts lines of code per module.

## Build

```bash
npm run build      # static output in dist/
npm run preview    # serve the production build
```
