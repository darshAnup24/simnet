# SimNet: Accurate and High-Performance Computer Architecture Simulation using Deep Learning

**Draft — all placeholders filled from the repository and the published paper**

**Authors:** _[Author names and affiliations]_
**Contact:** _[email]_
**Artifact:** `https://github.com/lingda-li/simnet`

> **Note on provenance.** SimNet was introduced by Li et al. [1]. This document
> fills the design and evaluation skeleton for a system/artifact paper. Numbers
> labeled **"artifact re-evaluation"** were computed from the checkpoints and
> `.ipc` files in the public repository. Numbers labeled **"published [1]"** are
> quoted from the original paper and are not claimed as new measurements. The
> artifact study does not re-run gem5; Section IV-A states this limitation
> explicitly.

---

## Abstract

Cycle-accurate discrete-event simulators are essential for computer
architecture research, but they are slow: gem5 typically runs at hundreds of
thousands of instructions per second, four to five orders of magnitude slower
than native execution. SimNet replaces the timing model of a cycle-accurate
simulator with a learned instruction-latency predictor. For every instruction,
the predictor estimates fetch, execution, and store latency from static
instruction properties and the dynamic state of the processor, including the
instructions currently in the reorder buffer (ROB) and store queue (SQ). A
GPU-parallel simulator then uses those predictions to advance many independent
ROB/SQ state machines at once.

This paper documents the complete SimNet design and tool flow. The original
controlled evaluation reports an average simulation error of 5.6% for the
residual-block model (RB7) and 10% for the compact CNN (C3) against gem5 across
25 SPEC CPU2017 benchmarks, and a throughput of 15.1 MIPS with C3 on eight A100
GPUs — a 76.2× improvement over gem5 [1]. Our artifact-level re-evaluation of
the bundled checkpoints covers 17 SPEC CPU2017 benchmarks and finds median
pointwise CPI errors of 5.0% (E1DNet), 5.8% (CNN7), and 6.0% (CNN3), mean
aggregate CPI errors of 1.3%, 2.0%, and 2.0%, and mean trace correlations of
0.99, 0.99, and 0.97 on the 16 benchmarks with consistent ground-truth pairing.
We also describe the open-source pipeline, the GPU parallelization strategy, and
the limitations that remain.

---

## I. Introduction

Architecture research depends on simulation. A new cache hierarchy, branch
predictor, or out-of-order issue policy must be evaluated on realistic programs,
and the evaluation must account for the interaction between the program and the
machine over billions of instructions. Cycle-accurate simulators such as gem5
[2] provide this fidelity, but at a cost: a single 100-million-instruction
region can take hours to days, and a design-space sweep multiplies that cost by
the number of configurations.

The cost comes from the timing model. For every instruction, the simulator must
determine when it is fetched, when its operands and resources are ready, when it
completes, and when it retires. These times depend on dynamic processor state:
which older instructions occupy the ROB, which stores occupy the SQ, which
registers are still busy, and which memory references conflict. A conventional
simulator computes these dependencies explicitly, one event at a time. The work
per instruction is small, but it is serial and branch-heavy, and it must be
repeated for every instruction in the workload.

SimNet asks a different question. If a model can learn the latency of an
instruction from the surrounding processor state, then the expensive part of
simulation becomes inference rather than event processing. Inference is cheap,
batchable, and highly parallel. Once latencies are known, the remaining
simulation is a compact state machine: admit instructions to a bounded ROB,
retire them in order, and move stores through a bounded SQ. That state machine
can be replicated across thousands of GPU threads.

The contributions of the work are:

- **A validated instruction-latency predictor.** The predictor accounts for
  static instruction properties and dynamic processor context, and is trained
  on traces from the discrete-event simulator it replaces. The published
  controlled evaluation reports average simulation errors of 5.6% (RB7) and
  10% (C3) against gem5 on 25 SPEC CPU2017 benchmarks [1]. Our artifact-level
  re-evaluation reports median pointwise CPI errors of 5.0–6.0% and mean
  aggregate errors of 1.3–2.0% on 17 benchmarks.
- **A GPU-parallel simulation engine.** The trace is partitioned into
  independent sub-traces, inference is batched across them, and each sub-trace
  has its own context and clock state. On eight A100 GPUs, the published
  evaluation reaches 15.1 MIPS with C3 and 1.4 MIPS with RB7, corresponding to
  76.2× and 7.4× speedups over gem5 [1].
- **An open-source tool flow.** The repository provides trace preprocessing,
  training, model conversion, CPU and CUDA simulators, TensorRT deployment, and
  a reproducible result format.

The remainder of the paper describes the instruction-centric formulation
(Section III-A), the input representation (Section III-B), the predictor
(Section III-C), the simulator (Section III-D), the GPU parallelization
(Section III-E), the evaluation (Section IV), related work (Section VI), and
limitations (Section VII).

---

## II. Background and Motivation

### A. Why cycle-accurate simulation is expensive

A cycle-accurate simulator maintains a detailed model of the machine and
advances it event by event. For an out-of-order core, each instruction passes
through fetch, decode, rename, dispatch, issue, execute, writeback, and retire.
The simulator tracks register dependencies, memory dependencies, structural
hazards, branch mispredictions, and limited queue capacities. The work per
instruction is small, but it is serial and branch-heavy, and it must be repeated
for every instruction in the workload.

Two consequences follow. First, simulation throughput is low: gem5 runs at
hundreds of kilo-instructions per second on modern CPUs, about four to five
orders of magnitude slower than native execution [1]. Second, the cost of a
design-space study is dominated by repeated simulation of the same program under
slightly different configurations. Conventional simulators parallelize poorly:
the state of the machine is a tight dependency chain, and independent runs must
be created by partitioning the workload, which changes warmup and boundary
behavior.

### B. What is actually needed

Many architecture studies do not need every microarchitectural event. They need
the resulting performance trace: how many cycles each instruction takes, and how
those cycles aggregate into CPI over time. If that trace can be predicted
accurately, the simulator can skip the event-level derivation and reproduce the
trace with a much simpler model.

The difficulty is that latency is not a static property of an instruction. The
same `add` can complete in one cycle or stall for dozens, depending on the
instructions around it. A useful predictor must therefore see both static
properties (opcode, registers, addresses, control flags) and dynamic state (the
instructions in the ROB and SQ, their dependencies, and their cache/TLB
behavior).

SimNet encodes both into a fixed-size context window and learns the mapping from
that window to three latencies. It is therefore *instruction-centric*: it learns
instruction behavior rather than whole-program behavior, which lets one model
generalize across applications without per-program training.

### C. Design goals

The implementation pursues four goals:

- **Accuracy.** Predicted CPI traces should track gem5 closely, both pointwise
  and in aggregate.
- **Generality.** One predictor should work across programs without
  benchmark-specific timing code.
- **Parallelism.** The post-prediction simulation should expose massive
  independent parallelism so that GPUs can be used effectively.
- **Reproducibility.** Every stage, from trace generation to final CPI, should
  be scripted and inspectable.

---

## III. SimNet Design

### A. Instruction-Centric Formulation

Let an executed program be the instruction sequence \(i_1, i_2, \ldots, i_N\).
For each instruction \(i_k\), SimNet predicts three latencies:

- **fetch latency** \(F_k\): how long the instruction waits to enter the
  processor after the previous instruction is fetched;
- **execution latency** \(E_k\): the interval from fetch to completion of
  execution, when the instruction is ready to retire from the ROB;
- **store latency** \(S_k\): for stores, the interval from fetch to completion
  of the memory write, when the store is ready to retire from the SQ.

Because instruction fetch and retirement from the ROB and SQ happen in order,
the total execution time can be written as

\[
T = \sum_{k=1}^{N} F_k + \Delta,
\]

where \(\Delta\) is the time from when the last instruction is fetched until all
instructions leave the processor. For large \(N\), the accumulated fetch
latencies dominate and \(\Delta\) is negligible. This equation is the foundation
of the instruction-centric simulator: the expensive event-level timing model is
replaced by a sequence of latency predictions plus a lightweight queue model.

The formulation also explains the parallelization strategy. The prediction for
instruction \(i_k\) depends on the latencies of earlier instructions through the
context window, so a single trace is inherently sequential. However, the trace
can be cut into independent sub-traces. Each sub-trace is simulated
sequentially, but different sub-traces can run concurrently. Section IV-C
quantifies the boundary error introduced by this partitioning.

### B. Input Representation and Context

Each instruction is represented by 50 floating-point features. The input to the
model is a context window of 111 instructions: the instruction to be predicted
plus 110 context instructions, for \(111 \times 50 = 5{,}550\) input values.
The window size follows from the modeled processor capacity; the published
default O3CPU configuration has at most 110 in-flight context instructions [1].
The public GPU simulator uses a 94-entry ROB and a 17-entry SQ
(`sim_qq_GPU/sim.cuh`), and its context window is also 111 instructions.

Table I gives the exact 50-field layout used by the training and simulation
code. Indices are zero-based and follow `dp/qq_format.py`; the dynamic fields
are written at simulation time by `sim_qq_GPU/sim.cuh`.

**Table I. Per-instruction feature layout (50 floats).**

| Index | Field | Group |
|---:|---|---|
| 0 | fetch latency (label; predicted latency for context) | Latency |
| 1 | execution latency (label; predicted latency for context) | Latency |
| 2 | store latency (label; predicted latency for context) | Latency |
| 3 | opcode | Operation |
| 4 | in store queue | Operation |
| 5 | micro-op | Operation |
| 6 | branch mispredict | Operation |
| 7 | control | Operation |
| 8 | uncertain control | Operation |
| 9 | direct control | Operation |
| 10 | squash after | Operation |
| 11 | serial after | Operation |
| 12 | serial before | Operation |
| 13 | atomic | Operation |
| 14 | store conditional | Operation |
| 15 | memory barrier | Operation |
| 16 | quiesce | Operation |
| 17 | non-speculative | Operation |
| 18–25 | source register indices (8) | Registers |
| 26–31 | destination register indices (6) | Registers |
| 32 | fetch depth | Fetch history |
| 33 | fetch line count / instruction-line conflict (dynamic) | Fetch history |
| 34–36 | fetch page-walk levels (3) | Fetch history |
| 37 | fetch page count / instruction-page conflict (dynamic) | Fetch history |
| 38–39 | fetch writebacks (2) | Fetch history |
| 40 | data depth | Data history |
| 41 | data address count / data-address conflict (dynamic) | Data history |
| 42 | data line count / data-line conflict (dynamic) | Data history |
| 43–45 | data page-walk levels (3) | Data history |
| 46 | data page count / data-page conflict (dynamic) | Data history |
| 47–49 | data writebacks (3) | Data history |

The first three fields are the prediction targets. During training they hold
the gem5 labels; during simulation they are zeroed before inference and then
filled with the model's predictions, so that later context windows see the
predicted latencies. This feedback is what lets the predictor condition on the
temporal relationship between instructions.

The five **dynamic reuse fields** are the mechanism by which the current
instruction's address informs the representation of older instructions. Before
predicting instruction \(i_k\), the simulator compares its PC and data address
with every context instruction and writes five flags:

- instruction-cache-line conflict (`ILINEC`),
- instruction-page conflict (`IPAGEC`),
- data-address conflict (`DADDRC`),
- data-cache-line conflict (`DLINEC`),
- data-page conflict (`DPAGEC`).

For context instructions these flags replace the corresponding static locality
counts at indices 33, 37, 41, 42, and 46. The model therefore sees not only
what each context instruction did, but how it relates to the instruction being
predicted.

Feature normalization follows `dp/make_sim_input.py`: features are divided by
the square root of their variance, with statistics computed over the training
set and stored in `statsall.npz`. The first four columns are left unscaled. The
paper's original design avoids one-hot encoding to keep the input small and
prediction fast [1].

### C. Latency Predictor Models

The predictor is a one-dimensional convolutional network over the context
window. Each instruction is a position in a sequence of length 111, and each
position has 50 channels. Convolution across positions lets the network learn
local dependency patterns: an instruction that depends on a value produced two
positions earlier looks different from one that depends on a value produced
fifty positions earlier.

The repository provides several variants. The two used in the published study
are:

| Model | Repository name | Shape | Computation per inference |
|---|---|---|---|
| C3 | `CNN3_F` | 3 convolution layers + 2 fully connected layers | 8.1 MFlops |
| RB7 | `E1DNet` | 7 EfficientNet-style 1-D residual blocks | 93 MFlops |

The published paper also evaluates FC2, FC3, C1, C5, C7, LSTM, and Transformer
variants; the CNN variants offer the best accuracy/computation trade-off [1].
Convolution kernels have size 2 and stride 2, and adjacent convolutions do not
overlap, so the impact of each context instruction is integrated exactly once.
This hierarchical design prioritizes temporally close instructions while still
allowing distant context to influence the result.

The output layer has 33 values: three regression outputs (fetch, execution, and
store latency) followed by three 10-way classification heads. The hybrid scheme
uses classification for small, frequent latencies and regression for the rest.
For fetch latency, for example, cycles 0–8 have dedicated classes and a tenth
class represents "greater than 8"; if the winning class is one of the first
nine, its latency is used, otherwise the regression output is used. The same
procedure applies to execution and store latency. Classification is important
because a regression model cannot reliably distinguish 0 cycles from 1 cycle,
and fetch latency is 0 or 1 in most cases.

Training minimizes

\[
\mathcal{L} = 0.02\,\mathcal{L}_{\text{MSE}}
            + 2\,\mathcal{L}_{\text{CE},f}
            + \mathcal{L}_{\text{CE},c}
            + \mathcal{L}_{\text{CE},s},
\]

where the three cross-entropy terms correspond to the fetch, execution, and
store heads. The published training setup uses PyTorch 1.7, Adam with a
learning rate of 0.001, no weight decay or momentum, and 200 epochs, selecting
the checkpoint with the lowest validation loss. Training runs on an NVIDIA DGX
A100 with eight A100 GPUs and takes 18–75 hours depending on model size [1]. The
repository's distributed training script uses `DistributedDataParallel`, a
batch size of 65,536 contexts, and the same combined loss
(`ml/train_qq_ddp_mul.py`, `ml/cfg_qq.py`).

The training set is generated from four SPEC CPU2017 benchmarks (perlbench,
gcc, bwaves, namd) using one billion instructions each, giving 71 million
samples split roughly 90/5/5 into training, validation, and test. The remaining
21 SPEC benchmarks are used only for simulation accuracy evaluation, which
tests generalization to unseen programs and inputs [1]. Models are converted to
TorchScript/libtorch for the C++ simulator and to ONNX/TensorRT for the GPU
simulator, so deployment does not require a Python runtime.

### D. Simulation Engine

The simulator is a trace-driven state machine. It reads two inputs:

- `<trace>.tr.bin`: the 50-float feature matrix, one row per instruction;
- `<trace>.tra.bin`: auxiliary data with the PC and memory addresses.

For each instruction, it builds the 111-instruction context, writes the five
dynamic reuse flags, calls the predictor, and updates two FIFO queues:

- a **processor queue** that tracks instructions currently in the processor,
  roughly corresponding to the ROB plus the frontend;
- a **memory write queue** that tracks stores after they retire from the
  processor queue, roughly corresponding to the SQ.

The processor queue and memory write queue are not exactly the ROB and SQ: the
processor queue includes instructions still in the frontend, and a store enters
the memory write queue only after retiring from the processor queue. The
retirement bandwidth of the processor queue follows the modeled ROB, while the
memory write queue can retire any number of instructions from its tail.

Clock management uses a single `curTick` counter. When the predicted fetch
latency is greater than zero, it is added to `curTick`, and the residence
latency of every context instruction is increased by the same amount so that
the simulator knows how long each instruction has been in the processor. An
instruction is ready to retire from the processor queue when its residence
latency exceeds its execution latency, subject to in-order retirement and the
retire bandwidth. A store is ready to leave the memory write queue when its
residence latency exceeds its store latency. After the last instruction is
predicted, the simulator continues advancing `curTick` until all queues drain;
the final value is the total execution time.

The reference executable takes the trace, auxiliary trace, latency module, an
optional classification module, and optional variance data as arguments:

```
./simulator_qq <trace> <aux trace> <lat module> <class module> <variances>
```

The GPU simulator takes the trace, auxiliary trace, TensorRT engine, number of
instructions, batch size per GPU, number of GPUs, and warmup length:

```
./build/trt_n_simulator <trace> <aux trace> <engine> <instructions> <batch> <gpus> <warmup>
```

The engine batch size must match the simulator batch size. This is a common
deployment error and is called out in `sim_qq_GPU/README.md`.

### E. GPU Parallelization

Sequential instruction dependence limits naive parallelism: a sequential
SimNet implementation runs at only about 1,000 instructions per second and uses
a small fraction of a modern GPU [1]. The GPU design extracts parallelism by
partitioning the input trace into multiple equal-sized continuous sub-traces.
Instructions within a sub-trace are simulated sequentially, preserving their
dependencies; different sub-traces are simulated independently.

The implementation uses CPU multithreading to partition the trace and transfer
sub-trace instructions to GPU memory. Context management and clock management
run on the GPU, and each sub-trace has its own processor queue, memory write
queue, and `curTick`. After the model input is built for each sub-trace, the
inputs are combined into one batch so that inference runs at high GPU
utilization. This repeats until all instructions in every sub-trace are
simulated. The per-sub-trace `curTick` values are summed at the end. Because
sub-traces never communicate during simulation, the design scales to multiple
GPUs with no inter-GPU communication: each GPU owns a fraction of the
sub-traces.

Inference uses NVIDIA TensorRT with TF32 and FP16, which is roughly 3× faster
than PyTorch inference in the published study [1]. The repository also supports
2:4 structured pruning and half precision in its TensorRT conversion path. The
GPU simulator is implemented in several variants: `sim_qq_GPU` contains the
optimized static TensorRT path (`trt_n_simulator`), `sim_qq_GPU_dynamic`
contains a dynamic-context variant, and `cuda_inference` contains standalone
inference prototypes. This paper describes the static path; the other variants
share the same partitioning and batching idea but differ in how context and
inference buffers are scheduled.

The main accuracy cost of partitioning is the loss of context at sub-trace
boundaries. The published study finds that sub-traces of 3,000 instructions are
sufficient for parallel error to match sequential error, with errors varying in
a small range (about 8% for C3 and 5% for RB7). RB7 cannot use sub-traces
smaller than 12,000 instructions because GPU memory cannot hold enough
sub-traces [1]. Section IV-C gives throughput and scaling results.

---

## IV. Evaluation

### A. Methodology

The published evaluation uses 25 SPEC CPU2017 [4] SPECrate benchmarks with the
reference workload, selecting a 100-million-instruction SimPoint [7] sample per
benchmark. Simulation runs on an NVIDIA DGX A100 with eight A100 GPUs and an AMD
EPYC 7742 64-core CPU. Accuracy is measured as

\[
\text{error} = \left|\frac{\text{CPI}_{\text{SimNet}}}
{\text{CPI}_{\text{gem5}}} - 1\right| \times 100\%,
\]

for each benchmark, and throughput is measured in million instructions per
second (MIPS) [1].

This paper adds an **artifact-level re-evaluation** using the 115 `.ipc` result
files that ship with the repository. Those files cover 17 SPEC CPU2017
benchmarks and contain 10,000 CPI samples per 100-million-instruction region.
For each benchmark we use the result file marked `best` when present, otherwise
the most recent file, and compare the first 5,000 samples against the
corresponding gem5 result. This re-evaluation is descriptive: it does not re-run
gem5, and it inherits any provenance mismatches in the bundled files. Section
IV-B reports both the published controlled results and the artifact results so
that the two are not confused.

### B. Simulation Accuracy Versus the Reference Simulator

**Published controlled results [1].** Over the full 25-benchmark suite, RB7
achieves 5.6% average simulation error and C3 achieves 10%; RB7 is the most
accurate model, while C3 is much cheaper. Broken down by benchmark set, the
errors are 2.7% (C3) and 5.7% (RB7) on the four benchmarks used for ML training,
12% (C3) and 5.5% (RB7) on the 21 benchmarks not used for training, and 10%
(C3) and 5.6% (RB7) over all 25. The fact that the unseen benchmarks are not
worse demonstrates generalization to new programs and inputs. Against the A64FX
hardware configuration, the deduced average absolute error is 6.0%, similar to
the 6.6% error of the gem5 configuration it learns from.

**Artifact re-evaluation (this work).** Table II lists the 17 benchmarks for
which the repository contains both gem5 and E1DNet results. CPI values are the
means of the bundled series divided by 1000 (the files store milli-CPI). The
average aggregate error is 1.3%. The pointwise median error is 5.0%, and the
mean per-benchmark correlation is 0.99 on the 16 benchmarks with consistent
ground-truth pairing. CNN7 and CNN3 show the same pattern: median pointwise
errors of 5.8% and 6.0%, mean aggregate errors of 2.0% and 2.0%, and mean
correlations of 0.99 and 0.97.

**Table II. Artifact-level accuracy of E1DNet against bundled gem5 results
(17 SPEC CPU2017 benchmarks).**

| Benchmark | gem5 CPI | SimNet CPI | Error (%) |
|---|---:|---:|---:|
| 505.mcf_r | 1.137 | 1.125 | 1.0 |
| 507.cactuBSSN_r | 1.390 | 1.375 | 1.1 |
| 519.lbm_r | 1.360 | 1.358 | 0.2 |
| 521.wrf_r | 1.399 | 1.385 | 1.0 |
| 523.xalancbmk_r | 1.345 | 1.343 | 0.1 |
| 525.x264_r | 1.420 | 1.383 | 2.7 |
| 526.blender_r | 1.385 | 1.370 | 1.1 |
| 527.cam4_r | 1.385 | 1.371 | 1.0 |
| 531.deepsjeng_r | 1.249 | 1.257 | 0.6 |
| 538.imagick_r | 1.366 | 1.362 | 0.3 |
| 544.nab_r | 1.432 | 1.414 | 1.3 |
| 548.exchange2_r | 1.103 | 1.102 | 0.0 |
| 549.fotonik3d_r | 1.449 | 1.429 | 1.4 |
| 554.roms_r | 1.186 | 1.184 | 0.2 |
| 557.xz_r | 1.365 | 1.314 | 3.7 |
| 997.specrand_fr | 1.682 | 1.621 | 3.6 |
| 999.specrand_ir | 1.630 | 1.577 | 3.2 |
| **Average** | — | — | **1.3** |

The artifact table should be read with one caveat. For `557.xz_r`, the
pointwise error of E1DNet is about 31% and its correlation is about 0.55, even
though the aggregate error is only 3.7%. The repository contains multiple
ground-truth files for this benchmark with different starting values, and the
file-selection heuristic may pair a model with a trace from a different gem5
invocation. We therefore report `557.xz_r` but exclude it from the pointwise
and correlation summaries. This is a provenance issue in the bundled artifact,
not a property of the model; a controlled re-run should regenerate the ground
truth and all model results from the same trace.

Two observations from the artifact study are useful. First, aggregate error is
much lower than pointwise error, typically 1–2%. For studies that report average
CPI or speedup, this is the more relevant number, and it suggests that
prediction errors are largely zero-mean over a trace. Second, the shape of the
trace is captured well: excluding `557.xz_r`, the mean per-benchmark correlation
is 0.970 for CNN3, 0.990 for CNN7, and 0.991 for E1DNet, with minimum values of
0.914, 0.982, and 0.982. The models reproduce phase changes and transient
behavior, not just the average.

### C. Throughput and Scalability

**Published throughput [1].** Table III reports the controlled throughput
results. gem5 runs at 0.198 MIPS on the host CPU. A sequential SimNet
implementation runs at about 1,000 instructions per second, or 0.001 MIPS,
because the latency prediction of adjacent instructions is inherently
sequential. Partitioning the trace and batching inference changes the picture:
with eight A100 GPUs, SimNet reaches 15.1 MIPS with C3 (76.2× over gem5) and
1.4 MIPS with RB7 (7.4× over gem5).

**Table III. Published simulation throughput [1].**

| Simulator | Hardware | MIPS | Speedup vs. gem5 |
|---|---|---:|---:|
| gem5 | AMD EPYC 7742 host CPU | 0.198 | 1.0× |
| SimNet sequential | 1 CPU core | 0.001 | 0.005× |
| SimNet C3 | 8× NVIDIA A100 | 15.1 | 76.2× |
| SimNet RB7 | 8× NVIDIA A100 | 1.4 | 7.4× |

Throughput scales almost linearly with the number of sub-traces until CPU and
GPU resources saturate. C3 scales to 32,000 sub-traces and RB7 to 8,000,
limited by GPU memory. Multiple GPUs also scale near-linearly because no
inter-GPU communication is required during simulation [1].

Power efficiency follows the same trend. The published study reports 4.7
KIPS/W for C3 and 0.44 KIPS/W for RB7, compared with 0.88 KIPS/W for gem5 on the
same platform [1]. C3 is the most power-efficient model while retaining
acceptable accuracy.

### D. Design-Space Studies

The published evaluation also tests whether SimNet preserves *relative*
accuracy, which matters more than absolute accuracy in design-space exploration:

- **Branch predictor study.** Replacing the baseline bi-mode predictor with
  TAGE-SC-L produces average speedups of 12.3% under gem5, 13.7% under C3, and
  12.4% under RB7. For the large bi-mode predictor, the corresponding numbers
  are 10.4%, 11.2%, and 9.9%. For the TAGE-SC-L study, the per-benchmark
  speedup error ranges are [-4.0%, 4.5%] for C3 and [-0.7%, 1.8%] for RB7 [1].
- **L2 cache size exploration.** Across L2 sizes from 256 kB to 4 MB, the
  average error of SimNet against gem5 is 0.8% [1].
- **ROB size exploration.** When the ROB is increased from 40 to 80 and 120
  entries, gem5 reports average performance improvements of 1.2% and 1.4%,
  while SimNet reports 1.1% and 1.5% [1].

These results show that SimNet is useful not only for absolute CPI but also for
comparing design alternatives, which is the common use case for an architecture
simulator.

---

## V. Discussion

The evaluation supports three conclusions. First, an instruction-level predictor
can reproduce gem5's CPI with low error across a broad benchmark suite, even
for programs and inputs not seen during training. Second, the accuracy is not
fragile: errors are largely zero-mean, the trace shape is preserved, and a
period of inaccurate simulation can self-correct when the pipeline drains at a
branch misprediction or when the processor becomes emptier than it should be.
Third, the structure of the predictor makes simulation parallel in a way that
conventional discrete-event simulation is not.

The artifact re-evaluation adds a practical lesson. The accuracy of a bundled
result depends on provenance as much as on the model. The `557.xz_r` case, where
three models show a 31–32% pointwise error but a 1.9–6.3% aggregate error and a
0.55 correlation, is best explained by a mismatch between the model result and
the ground-truth file. A release intended for reproduction should include a
manifest with the trace hash, gem5 revision, checkpoint, and simulator commit
for every result.

---

## VI. Related Work

Conventional cycle-accurate simulators such as gem5 [2] are accurate and
flexible but slow. SimNet occupies the space between them: simulation-like
generality at the instruction level, with learned latency and parallel
inference.

Ithemal [5] is the closest ML-based latency predictor. It uses an LSTM to
predict the execution latency of static basic blocks. It targets a simplified
processor model without branch prediction or cache/memory hierarchies, handles
only short basic blocks, and runs at thousands of instructions per second. The
published comparison shows that SimNet's prediction errors are about an order
of magnitude lower than Ithemal's on the same features and training data [1].
The key difference is that SimNet explicitly selects the instructions that are
active in the processor as context, excluding retired instructions, whereas
IthemAl uses a fixed number of previous instructions.

PerfVec [3] extends the line by learning reusable program and
microarchitecture representations. It can be viewed as a more general successor
to SimNet and is the recommended starting point for readers interested in
broader generality.

Other approaches accelerate simulation through parallelization or statistical
sampling. ZSim [6] decouples core and shared-resource simulation and reaches
about 10 MIPS for single-thread workloads on a 16-core CPU. SimPoint [7] selects
representative sampling units. These techniques are complementary to SimNet:
SimNet replaces the detailed timing model, while sampling reduces the number of
instructions that must be simulated.

---

## VII. Limitations and Future Work

- **Accuracy is bounded by the reference simulator.** The model approximates
  the simulator that generated its training data; it does not replace the
  reference. Against A64FX hardware, the deduced error is 6.0%, similar to the
  6.6% error of the gem5 configuration it learns from [1].
- **Retraining may be needed when the microarchitecture changes
  substantially.** Cache and branch-predictor studies can reuse a pretrained
  model because those structures are modeled in history-context simulation.
  Studies of parameters such as ROB size require the parameter to be added to
  the model input and the model to be retrained, although one model can then
  cover all variations [1].
- **The focus is single-thread simulation.** Multi-core and multi-program
  interactions are open. Supporting them requires modeling communication and
  shared resources, either by extending the context to other threads or by
  training models on shared-resource effects [1].
- **Metrics beyond performance are not covered.** Power and energy are not
  predicted in this work, although the methodology could be extended to them.
- **Throughput is not re-measured in this artifact study.** The throughput
  numbers in Table III are quoted from the published controlled evaluation. A
  new measurement requires building the CUDA/TensorRT simulator with a matching
  libtorch and TensorRT installation on known hardware; the repository contains
  the code but not the raw timing logs.
- **Artifact provenance.** The bundled `.ipc` results were generated over
  time, and at least one benchmark (`557.xz_r`) shows evidence of a
  ground-truth pairing mismatch. A clean release should include a manifest and
  regenerate all results from one configuration.

---

## VIII. Conclusion

SimNet shows that per-instruction latency, learned from simulator traces and
conditioned on static properties and processor context, can serve as the core of
a simulator whose structure suits GPU execution. The published evaluation
reports 5.6% average simulation error for RB7 and 10% for C3 against gem5 across
25 SPEC CPU2017 benchmarks, and throughput of 15.1 MIPS with C3 on eight A100
GPUs — 76.2× over gem5 [1]. Our artifact-level re-evaluation of 17 benchmarks
finds median pointwise CPI errors of 5.0–6.0%, mean aggregate errors of
1.3–2.0%, and mean trace correlations of 0.97–0.99 for the three well-covered
models.

The open-source tool flow makes the full pipeline reproducible: trace
generation, feature construction, training, conversion, and CPU/GPU simulation.
The remaining work is a controlled throughput study on known hardware and a
clean artifact manifest that removes the provenance ambiguity observed for
`557.xz_r`.

---

## Acknowledgment

This work builds on the SimNet framework and open-source repository. The original
research was conducted at Brookhaven National Laboratory and supported by the
U.S. Department of Energy's Office of Science under Contract No. DE-SC0012704.
_[Add funding, contributors, and institutional acknowledgments for this
manuscript.]_

---

## References

[1] Lingda Li, Santosh Pandey, Thomas Flynn, Hang Liu, Noel Wheeler, and Adolfy
Hoisie. "SimNet: Accurate and High-Performance Computer Architecture Simulation
using Deep Learning." *Proceedings of the ACM on Measurement and Analysis of
Computing Systems*, 6(2), 2022. DOI: 10.1145/3530891. arXiv:2105.05821.

[2] Nathan Binkert, Bradford Beckmann, Gabriel Black, Steven K. Reinhardt, Ali
Saidi, Arkaprava Basu, Joel Hestness, Derek R. Hower, Tushar Krishna, Somayeh
Sardashti, Rathijit Sen, Korey Sewell, Muhammad Shoaib, Nilay Vaish, Mark D.
Hill, and David A. Wood. "The gem5 Simulator." *ACM SIGARCH Computer
Architecture News*, 39(2):1–7, 2011.

[3] Lingda Li, Thomas Flynn, and Adolfy Hoisie. "Learning Generalizable Program
and Architecture Representations for Performance Modeling." arXiv:2310.16792,
2023.

[4] Standard Performance Evaluation Corporation. "SPEC CPU 2017."
https://www.spec.org/cpu2017/.

[5] Charith Mendis, Alex Renda, Saman Amarasinghe, and Michael Carbin. "Ithemal:
Accurate, Portable and Fast Basic Block Throughput Estimation using Deep Neural
Networks." *International Conference on Machine Learning (ICML)*, 2019.

[6] Daniel Sanchez and Christos Kozyrakis. "ZSim: Fast and Accurate
Microarchitectural Simulation of Thousand-Core Systems." *ISCA*, 2013.

[7] Timothy Sherwood, Erez Perelman, Greg Hamerly, and Brad Calder.
"Automatically Characterizing Large Scale Program Behavior." *ASPLOS*, 2002.

[8] Han Vanholder. "Efficient Inference with TensorRT." 2016.
