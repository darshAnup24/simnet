# SimNet feature schema (P1)

`simnet_schema.json` is the single source of truth for the SimNet QQ
instruction feature record, context window layout, labels and model artifact
metadata contract. Python and C++ code consume generated constants instead of
duplicating field indices.

## Files

| Path | Purpose |
|------|---------|
| `schema/simnet_schema.json` | Canonical, versioned schema (v1): 50-field record, 111-row context, labels, metadata contract. |
| `schema/generate.py` | Validates the JSON and generates `schema/generated/schema.py` and `sim/simnet_schema.h`; `--check` fails when outputs are stale. |
| `schema/context.py` | Python reference implementation of the QQ record + context builder (mirrors `Queue::make_input_data` / `update_fetch_cycle`). |
| `schema/parity.py`, `schema/parity_extractor.cpp` | Standalone C++ extractor (plain `g++`, no LibTorch) and Python↔C++ parity harness. |
| `schema/meta.py` | Build/validate `<model>.meta.json` sidecars; CLI via `python ml/simnet_meta.py`. |
| `schema/artifacts.py` | Scan model directories and report sidecar validation status. |
| `schema/ui/` | Zero-dependency local UI showing schema, context heatmap, artifacts and parity results. |
| `tests/test_p1_schema.py` | Generator, parity, metadata guard (C++ and Python), converter wiring and UI API tests. |

## Record and context layout (v1)

- **Record**: 50 `float32` fields (`td_size = 50`).
  - `0..2`: `fetch_latency`, `complete_latency`, `store_latency`
  - `3`: `opcode`, `4`: `in_sq`, `5..17`: decode/control flags, `18..31`: source/destination registers
  - `32..49`: fetch/data depth, walk depths, writebacks and runtime conflict bits
- **Runtime-updated bits** (`33, 37, 41, 42, 46`): for every older ROB and SQ entry
  relative to the newly fetched instruction — icache line, icache walk-addr count,
  data addr range overlap, data cache line, data walk-addr count.
- **Context window**: 111 rows = 94 ROB + 17 SQ, flattened to 5550 floats
  (`[1, 5550]`). Slot 0 is the new instruction; older ROB entries follow
  newest→oldest, then SQ entries newest→oldest, then zero padding.
- **Labels**: `fetch` / `complete` / `store` latencies, 10 classes each;
  `complete` classes start at 6, `store` classes start at 10, class 9 is overflow.
- **Spec hash**: canonical SHA-256 of the JSON (excluding `description`) is
  emitted as `SPEC_HASH` in both generated files.

## Model artifact metadata

Every exported model has a sibling sidecar `<model>.meta.json`.
`ml/convert.py` and `ml/convert_single.py` write it automatically after saving.
Required fields include:

- `meta_schema` / `meta_schema_version`
- `feature_schema_version`, `feature_spec_hash`
- `record_size`, `context_size`, `input_shape` (`[1, 5550]`), `input_length`
- `task` (`regression` / `classify` / `combined`), `framework`
- `num_classes`, `min_complete_lat`, `min_store_lat`, `outputs`
- `model_sha256` (SHA-256 of the model file)
- optional `latency_table` and `normalization`

Write or validate a sidecar for an existing artifact:

```bash
python ml/simnet_meta.py write path/to/model.pt --task regression --framework torchscript
python ml/simnet_meta.py validate path/to/model.pt
python ml/simnet_meta.py validate bak_models/    # scan all artifacts
```

`sim/simulator_qq.cpp` and `sim/simulator_qq_pa.cpp` call
`simnet_meta::enforce_model_metadata()` **before** loading the TorchScript
module. Missing sidecars, spec/shape/label mismatches, or model SHA-256
mismatches cause the simulator to refuse the artifact and exit non-zero.
They also `static_assert` their local feature/context constants against
`sim/simnet_schema.h` so drift fails to compile.

Legacy models without sidecars can be temporarily allowed with:

```bash
SIMNET_ALLOW_LEGACY_MODELS=1 ./simulator_qq ...
```

## Commands

From the repository root:

```bash
make -f schema/Makefile generate   # regenerate Python + C++ headers
make -f schema/Makefile check      # fail if generated files are stale
make -f schema/Makefile parity     # Python <-> C++ feature parity
make -f schema/Makefile test       # full P1 test suite
make -f schema/Makefile ui         # open local UI at http://127.0.0.1:8765/
```

Or run the UI server directly without opening a browser:

```bash
python schema/ui/server.py --host 127.0.0.1 --port 8765
```

UI API endpoints:

- `GET /api/overview` — schema summary, generated-file status, metadata contract
- `GET /api/demo-context?case=<fixture>` — 111×50 context matrix for heatmap
- `GET /api/artifacts?dirs=a,b` — scan and validate sidecars (paths restricted to repo root)
- `GET /api/validate?path=<model>` — validate one artifact
- `GET /api/parity` / `POST /api/parity/run` — run Python↔C++ parity fixtures

The UI is dependency-free vanilla HTML/CSS/JS and works offline.

## Adding / changing features

1. Edit `schema/simnet_schema.json` (bump `version` on breaking changes).
2. Run `python schema/generate.py`.
3. Update `sim/simulator_qq.cpp` field order/layout if the record changed; its
   `static_assert`s and parity tests will flag drift.
4. Run `python -m schema.parity` and `pytest tests/test_p1_schema.py`.
5. Existing models must be re-exported (or sidecars rewritten with matching
   hash) because `feature_spec_hash` changes.

Note: legacy simulator variants (`simulator.cpp`, `simulator_q.cpp`,
`simulator_rr.cpp`, `simulator_1121.cpp`, `simulator_half.cpp`) use older or
different feature layouts/context sizes and are intentionally not guarded by
the QQ v1 schema; only the QQ layout (`simulator_qq`, `simulator_qq_pa`) is
enforced.
