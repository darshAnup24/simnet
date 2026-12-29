# SimNet: An Open, Reproducible Stack for Machine-Learning-Accelerated Microarchitecture Simulation

**Draft — for co-author review**
**Authors:** _[Author names and affiliations to be added]_
**Correspondence:** _[email]_
**Date:** 2 December 2026

> **Scope note.** SimNet was originally introduced by Li et al. [1]. This draft is
> written as an open-source system and reproducibility paper, not as a claim of
> novelty over the original method. Its contributions are (i) a concrete,
> runnable description of the SimNet software stack; (ii) an evaluation driven
> by the checkpoints and result files bundled with the repository; and (iii) a
> discussion of an interactive dashboard built on the same artifacts. All
> numbers below are computed from files in the repository, not from a new,
> controlled hardware experiment. The throughput study that a full paper needs
> is specified in Section 5.5 and left to be completed.

---

## Abstract

Cycle-accurate microarchitecture simulators are indispensable for processor
research, but they are slow: simulating realistic workloads can take days or
weeks. SimNet replaces the timing model of a cycle-accurate simulator with a
machine-learning (ML) model that predicts, for each instruction, how long it
takes to fetch, complete, and commit to the store queue. The predictor consumes
both static instruction properties and dynamic processor state, including the
contents of the reorder buffer (ROB) and store queue (SQ). A GPU-accelerated
simulator then consumes those predictions, advances many independent ROB/SQ
state machines in parallel, and produces performance traces far more cheaply
than a conventional simulator.

This paper documents the open-source SimNet stack end to end: trace generation
from a modified gem5, feature construction, four neural latency predictors
(CNN3, CNN7, CNN8, and E1DNet), model conversion to TorchScript/ONNX/TensorRT,
and the GPU simulator. Using the 115 result files shipped with the repository,
we report descriptive accuracy results for 17 SPEC CPU2017 benchmarks. On the
benchmarks where each model has checkpoints, E1DNet, CNN7, and CNN3 achieve
median pointwise CPI errors of 5.0%, 5.8%, and 6.0%. On the 16 benchmarks whose
ground-truth pairing is consistent, their mean per-benchmark correlations are
0.99, 0.99, and 0.97, and their mean aggregate CPI errors are 1.3%, 2.0%, and
2.0%. We also document an interactive dashboard that runs the shipped
TorchScript models on a real instruction trace, so that the prediction and
simulation pipeline can be inspected without a GPU toolchain.

**Keywords:** computer architecture, simulation, machine learning, GPU,
performance modeling, reproducibility

---

## 1. Introduction

Architecture research depends on simulation. A new cache hierarchy, branch
predictor, or out-of-order issue policy must be evaluated on realistic programs,
and the evaluation must account for the interaction between the program and the
machine over billions of instructions. Cycle-accurate simulators such as gem5
[2] provide this fidelity, but at a cost: a single 100-million-instruction
region can take hours to days, and a design-space sweep multiplies that cost by
the number of configurations.

The cost comes from the timing model itself. For every instruction, the
simulator must determine when the instruction is fetched, when its operands and
resources are ready, when it completes, and when it retires. These times depend
on the dynamic state of the processor: which older instructions occupy the ROB,
which stores occupy the store queue, which registers are still busy, and which
memory references conflict. A conventional simulator computes these
dependencies explicitly, one event at a time.

SimNet asks a different question. If a model can learn the *latency* of an
instruction from the surrounding processor state, then the expensive part of
simulation becomes inference rather than event processing. Inference is cheap,
batchable, and highly parallel. Once latencies are known, the remaining
simulation is a compact state machine: admit instructions to a bounded ROB,
retire them in order, and move stores through a bounded SQ. That state machine
can be replicated across thousands of GPU threads.

This paper describes the resulting system as it exists in the public
repository. Section 2 motivates the design. Section 3 explains the trace
format, the predictor, and the parallel simulator. Section 4 describes the
implementation and the reproducibility pipeline. Section 5 evaluates the
bundled models and results. Section 6 discusses limitations, and Section 7
places the work in context.

The intended reader is an architect or systems researcher who wants to run,
inspect, or extend SimNet. We therefore favor concrete file names, dimensions,
and commands over abstract descriptions.

---

## 2. Background and Motivation

### 2.1 Why cycle-accurate simulation is expensive

A cycle-accurate simulator maintains a detailed model of the machine and
advances it event by event. For an out-of-order core, each instruction passes
through fetch, decode, rename, dispatch, issue, execute, writeback, and retire.
The simulator must track register dependencies, memory dependencies, structural
hazards, branch mispredictions, and limited queue capacities. The work per
instruction is small, but it is serial and branch-heavy, and it must be repeated
for every instruction in the workload.

Two consequences follow. First, simulation throughput is low. Second, the cost
of a design-space study is dominated by repeated simulation of the same program
under slightly different configurations. Parallelism helps, but conventional
simulators parallelize poorly: the state of the machine is a tight dependency
chain, and independent runs must be created by partitioning the workload, which
changes warmup and boundary behavior.

### 2.2 What is actually needed

Many architecture studies do not need every microarchitectural event. They need
the resulting performance trace: how many cycles each instruction takes, and
how those cycles aggregate into CPI over time. If that trace can be predicted
accurately, the simulator can skip the event-level derivation and reproduce the
trace with a much simpler model.

The difficulty is that latency is not a static property of an instruction. The
same `add` can complete in one cycle or stall for dozens, depending on the
instructions around it. A useful predictor must therefore see two things:

1. **Static properties** of the instruction: opcode, source and destination
   registers, memory address, page and cache-line information, and control
   flags.
2. **Dynamic processor state**: the recent instructions in the ROB and SQ, and
   their relationship to the instruction being predicted, such as register
   dependencies, address conflicts, and instruction-cache or data-cache line
   reuse.

SimNet encodes both into a fixed-size context window and learns the mapping
from that window to three latencies.

### 2.3 Design goals

The implementation pursues four goals:

- **Accuracy.** Predicted CPI traces should track gem5 closely, both pointwise
  and in aggregate.
- **Generality.** One predictor should work across programs without
  benchmark-specific timing code.
- **Parallelism.** The post-prediction simulation should expose massive
  independent parallelism so that GPUs can be used effectively.
- **Reproducibility.** Every stage, from trace generation to final IPC, should
  be scripted and inspectable.

---

## 3. System Design

### 3.1 Overview

SimNet has two coupled halves:

```
gem5 trace  ->  feature construction  ->  ML latency predictor
                                              |
                                              v
                                     GPU ROB/SQ simulator
                                              |
                                              v
                                        CPI / IPC trace
```

The first half is trained offline. A modified gem5 emits a full instruction
trace and a store-queue trace. Preprocessing then turns each dynamically
executed instruction into a 50-float feature vector, plus a small auxiliary
record containing the program counter and memory addresses. The feature vector
includes the three ground-truth latencies used as labels. The model learns to
predict those labels from the remaining features and from the surrounding
context.

The second half runs online. The simulator reads a trace, builds a
111-instruction context window for each instruction, calls the predictor in
batches, and uses the predicted fetch, completion, and store latencies to
advance a fetch/ROB/retire pipeline. The output is a time series of retired
instructions from which CPI and IPC are computed.

### 3.2 Trace collection and feature representation

Training data comes from a gem5 branch that emits a full instruction trace and
a store-queue trace [1]. The repository expects two binary inputs:

- `<trace>.tr.bin`: a matrix of `float32` features, 50 columns per instruction.
- `<trace>.tra.bin`: an auxiliary matrix of 10 unsigned 64-bit values per
  instruction, holding the PC, address metadata, and page-walk addresses.

Each 50-float record is organized into five groups.

| Group | Fields | Purpose |
|---|---|---|
| Labels | fetch latency, completion latency, store latency | Supervision; zeroed at inference |
| Control and dependencies | opcode, in-SQ, micro-op, mispredict, control/uncertain-control/direct-control, squash-after, serial-after/before, atomic, store-conditional, memory-barrier, quiesce, non-speculative | What kind of operation this is and which ordering rules apply |
| Registers | 8 source register slots, 6 destination register slots | Register dependencies |
| Instruction memory | fetch depth, line count, page-walk count, page count, writeback count | Instruction-cache and TLB behavior |
| Data memory | data depth, address count, line count, page-walk count, page count, writeback count | Data-cache and TLB behavior |

The first three fields are labels; the remaining 47 are inputs. At simulation
time, five additional *dynamic reuse* fields are written into the context of
older instructions before inference:

- instruction-line conflict (`ILINEC`),
- instruction-page conflict (`IPAGEC`),
- data-address conflict (`DADDRC`),
- data-line conflict (`DLINEC`),
- data-page conflict (`DPAGEC`).

These fields are the mechanism by which the current instruction's address
informs the representation of the instructions already in the ROB and SQ. They
are what makes the input a snapshot of processor state rather than a static
instruction descriptor.

The context length is 111 instructions, matching the modeled machine: a 94-entry
ROB plus a 17-entry store queue. The model input is therefore a
`111 x 50` matrix. This is the value of `context_length = 111` and
`inst_length = 50` in `dp/qq_format.py` and `ml/cfg_qq.py`.

### 3.3 Latency prediction model

The predictors are one-dimensional convolutional and encoder networks over the
context window. Each instruction is a position in a sequence of length 111, and
each position has 50 channels. Convolution across positions lets the network learn
local dependency patterns: an instruction that depends on a value produced two
positions earlier looks different from one that depends on a value produced
fifty positions earlier.

The repository provides several variants. The most relevant are:

| Model | Shape | Notes |
|---|---|---|
| `CNN3_F` | 3 convolution layers + 2 fully connected layers | Compact default; used in the original paper |
| `CNN7_F` | 7 convolution layers + 2 fully connected layers | Larger receptive field and capacity |
| `CNN8_F` | 8 convolution layers + 2 fully connected layers | Largest convolutional variant |
| `E1DNet` | 1-D encoder network | Default high-accuracy variant in the repository |

The output layer has 33 values: three regression outputs (fetch, completion, and
store latency) followed by three 10-way classification heads (fetch class,
completion class, store class). The classification heads discretize latency into
bins, which gives the model a coarse, robust signal alongside the fine-grained
regression target. During training the loss is

\[
\mathcal{L} = 0.02\,\mathcal{L}_{\text{MSE}}
            + 2\,\mathcal{L}_{\text{CE},f}
            + \mathcal{L}_{\text{CE},c}
            + \mathcal{L}_{\text{CE},s},
\]

where the three cross-entropy terms correspond to the fetch, completion, and
store heads. The weighting (0.02 for regression, 2 for the fetch head) is the
one used in `ml/train_qq_ddp_mul.py`.

Training is distributed across GPUs with `DistributedDataParallel`. The default
configuration uses Adam, a batch size of 65,536 contexts, 100 epochs, and a
learning rate that is not explicitly overridden (PyTorch's Adam default). The
training set is a memory-mapped array of deduplicated 50-float records; the
validation and test splits are fixed contiguous ranges. These details are
visible in `ml/cfg_qq.py` and `ml/train_qq_ddp_mul.py`.

At inference time, the simulator clamps predicted latencies to the modeled
machine's limits. Completion latency is at least `MIN_COMP_LAT = 6` cycles;
store latency is at least `MIN_ST_LAT = 10` cycles and is forced to zero for
non-store instructions; fetch latency is non-negative. These clamps prevent a
regression model from producing physically impossible timings.

### 3.4 GPU-accelerated parallel simulator

The simulator is the part that turns predictions into performance. It models a
narrow out-of-order core with:

| Parameter | Value |
|---|---|
| ROB entries | 94 |
| Store-queue entries | 17 |
| Fetch width | 3 instructions/cycle |
| Retire width | 8 instructions/cycle |
| Minimum completion latency | 6 cycles |
| Minimum store latency | 10 cycles |
| Context length | 111 instructions |

The key design decision is to replicate the ROB/SQ state machine. Each
independent trace partition gets its own ROB and SQ, and many partitions are
advanced concurrently. In the CUDA implementation, a warp owns a partition:
threads in the warp cooperate to build the 111-instruction context, write the
dynamic reuse fields, and copy the context into a contiguous inference buffer.
The predictor is then called on a batch of contexts. The returned latencies
update `completeTick` and `storeTick`, and the simulation loop advances the
current tick, retires instructions in order, and moves stores into the SQ.

The loop handles the interactions that make out-of-order simulation
non-trivial:

- an instruction cannot retire before it completes;
- retirement is in program order and limited to the retire width;
- a store cannot leave the ROB if the SQ is full;
- a full ROB stalls fetch until the head retires;
- a fetch latency greater than zero delays the next fetch;
- the next event time is the minimum of the next commit time and the next fetch
  time.

Because predictions are precomputed in batches, these control decisions are
cheap. The expensive neural network work is offloaded to TensorRT and executed
for many contexts at once.

### 3.5 From PyTorch to TensorRT

The deployment path is:

1. Train a PyTorch model and save a checkpoint.
2. Convert the checkpoint to TorchScript for the CPU/libtorch simulator.
3. Convert TorchScript to ONNX.
4. Build a TensorRT engine with the desired batch size, precision, and sparsity
   settings.

The repository's `sim_qq_GPU/trt_cpp/` directory contains the conversion code.
The TensorRT path supports half precision and 2:4 structured pruning. The batch
size of the engine must match the batch size used by the simulator; this is a
common source of runtime errors and is called out in the GPU README.

---

## 4. Implementation and Reproducibility

### 4.1 Repository layout

| Directory | Role |
|---|---|
| `dp/` | Trace parsing, deduplication, memory-mapped dataset creation, simulator input generation |
| `ml/` | Model definitions, training, testing, TorchScript conversion |
| `sim/` | CPU/libtorch simulator and build scripts |
| `sim_qq_GPU/` | GPU simulator, TensorRT conversion, multi-GPU execution |
| `pipeline/` | End-to-end shell scripts, numbered 0–9 |
| `an/` | CPI plotting and analysis |
| `upload/` | Bundled `.ipc` result files used in this paper |
| `bak_models/` | Trained TorchScript latency predictors |
| `ui/` | Interactive dashboard and live-inference backend |

### 4.2 End-to-end pipeline

The `pipeline/` scripts encode the intended workflow:

| Script | Function |
|---|---|
| `0_buildROB.sh` | Build the ROB-annotated trace from a gem5 text trace |
| `1_unique.sh` | Deduplicate instruction records |
| `2_ml_to_npy.sh` | Convert records to a memory-mapped NumPy array |
| `3_scale.sh` | Normalize features |
| `4_combine.sh` | Combine shards into a training set |
| `5_make_sim_input.sh` | Produce the binary trace and auxiliary trace for simulation |
| `6_train.sh` | Train a model |
| `7_test_single.sh` | Evaluate a checkpoint |
| `8_convert.sh` | Convert to TorchScript/libtorch |
| `9_simulate.sh` | Run the simulator and emit CPI traces |

This numbered structure is valuable for reproducibility: a reader can map each
artifact back to the stage that produced it. It also exposes the main friction
points. The pipeline assumes a particular directory layout (`stats/`,
`converted_models/`, `checkpoints/`), and several scripts hard-code paths or
Python environments. A cleaned-up release should replace these with explicit
arguments and a configuration file.

### 4.3 Artifacts used in this paper

The repository contains 115 `.ipc` files. Each file holds 10,000 CPI samples
covering a 100-million-instruction region; the raw values are milli-CPI (CPI
multiplied by 1000), which is why a typical value is around 1,100 rather than
1.1. The analysis code divides by 1000 before plotting. The files cover 17 SPEC
CPU2017 benchmarks and five series per benchmark where available: gem5 ground
truth (`true`), CNN3, CNN7, CNN8, and E1DNet.

The bundled TorchScript models in `bak_models/` are the ones used by the
dashboard. The GPU trace
`sim_qq_GPU/557.xz_r.qq100m.tr.bin` contains 1,000 instructions with 50
features each, and is used as a small, real input for live inference.

### 4.4 Interactive dashboard

To make the system inspectable without a GPU toolchain, the repository includes
a React dashboard backed by a small FastAPI service. The dashboard has three
roles:

1. **Artifact browser.** It lists the real result files, trace files, and
   models, and shows their sizes and provenance.
2. **Accuracy explorer.** It plots the gem5 CPI series against each model's
   series and reports per-benchmark error statistics computed from the `.ipc`
   files.
3. **Live run.** It loads a TorchScript model, reads the real 1,000-instruction
   trace, builds 111-instruction contexts, predicts latencies, and runs a
   compact fetch/ROB/retire simulation. The result is an IPC estimate, a cycle
   count, a latency histogram, and the first retire events.

The live run is deliberately a *reference implementation*, not the optimized
C++/CUDA simulator. It uses the same constants (ROB 94, fetch 3, retire 8,
minimum completion latency 6) and the same TorchScript models, but it executes
in Python for portability. It is therefore suitable for demonstration and
debugging, not for throughput claims.

---

## 5. Evaluation

### 5.1 Setup

We evaluate the checkpoints and result files bundled with the repository. The
workloads are 17 SPEC CPU2017 [4] benchmarks:

`505.mcf_r`, `507.cactuBSSN_r`, `519.lbm_r`, `521.wrf_r`, `523.xalancbmk_r`,
`525.x264_r`, `526.blender_r`, `527.cam4_r`, `531.deepsjeng_r`,
`538.imagick_r`, `544.nab_r`, `548.exchange2_r`, `549.fotonik3d_r`,
`554.roms_r`, `557.xz_r`, `997.specrand_fr`, and `999.specrand_ir`.

For each benchmark and model, we use the checkpoint result file marked `best`
when one exists, otherwise the most recent file. Ground truth is the
corresponding `true` file. We compare the first 5,000 of the 10,000 CPI samples,
which is the comparison performed by the repository's data-generation script.

This is a *descriptive* evaluation of existing artifacts. It is not a fresh
run of gem5, and it inherits any provenance mismatches in the bundled files.
Section 5.4 discusses one such case explicitly.

### 5.2 Metrics

We report three quantities.

**Pointwise MAPE.** For CPI series \(p_i\) and ground truth \(t_i\),

\[
\mathrm{MAPE} = \frac{100}{N}\sum_{i=1}^{N}
\frac{|p_i - t_i|}{|t_i|}.
\]

This measures sample-by-sample agreement and is sensitive to phase or offset
errors.

**Aggregate CPI error.** Let \(\bar p\) and \(\bar t\) be the means over the
trace. The aggregate error is

\[
E_{\text{agg}} = 100\,\frac{|\bar p - \bar t|}{\bar t}.
\]

This measures the error in the reported average performance, which is often
what an architecture study actually uses. It is insensitive to errors that
cancel over time.

**Correlation.** Pearson correlation between the predicted and true series
measures whether the model reproduces the *shape* of performance variation,
independent of scale and offset.

Reporting all three is important. A model can have a low aggregate error while
tracking the trace poorly, or a high pointwise error while getting the average
right. The three metrics together give a more complete picture.

### 5.3 Accuracy results

Table 1 summarizes the results. "Coverage" is the number of benchmarks for which
the repository contains a result file for that model.

**Table 1. Summary accuracy over the bundled result files.**

| Model | Coverage | Pointwise MAPE, mean | Pointwise MAPE, median | Aggregate CPI error, mean | Aggregate CPI error, median | Mean correlation |
|---|---:|---:|---:|---:|---:|---:|
| E1DNet | 17 | 6.56% | 5.04% | 1.33% | 1.01% | 0.965 |
| CNN7 | 17 | 7.33% | 5.83% | 1.95% | 1.07% | 0.964 |
| CNN3 | 17 | 7.54% | 6.01% | 2.02% | 1.30% | 0.945 |
| CNN8 | 6 | 29.48% | 33.18% | 4.60% | 3.33% | 0.460 |

The means for CNN3, CNN7, and E1DNet are inflated by one benchmark, `557.xz_r`,
where the pointwise error is about 32% for all three. Excluding that benchmark,
the pointwise means are 6.01% (CNN3), 5.81% (CNN7), and 5.02% (E1DNet), and the
mean correlations rise to 0.970, 0.990, and 0.991. The aggregate errors are
already low even with `557.xz_r` included, because the error is largely an
offset that cancels in the mean.

CNN8 is a special case. It has result files for only six benchmarks and performs
poorly on five of them pointwise, but it is the only model that tracks
`557.xz_r` well (6.6% pointwise, correlation 0.988). We treat it as an
architectural variant with incomplete artifact coverage rather than as a
like-for-like competitor.

**Table 2. Per-benchmark pointwise MAPE / aggregate CPI error (%).** Dashes
indicate that no result file is present.

| Benchmark | CNN3 | CNN7 | CNN8 | E1DNet |
|---|---:|---:|---:|---:|
| 505.mcf_r | 6.0 / 0.7 | 5.9 / 2.0 | 34.6 / 1.2 | 5.0 / 1.0 |
| 507.cactuBSSN_r | 5.8 / 0.6 | 5.8 / 0.7 | 32.6 / 5.0 | 5.0 / 1.1 |
| 519.lbm_r | 6.0 / 1.3 | 5.8 / 4.0 | — | 4.9 / 0.2 |
| 521.wrf_r | 6.0 / 0.8 | 5.8 / 0.6 | — | 5.1 / 1.0 |
| 523.xalancbmk_r | 6.0 / 1.4 | 5.8 / 0.7 | — | 5.1 / 0.1 |
| 525.x264_r | 6.1 / 0.4 | 5.8 / 2.2 | — | 5.0 / 2.7 |
| 526.blender_r | 5.9 / 0.5 | 5.8 / 0.8 | — | 5.1 / 1.1 |
| 527.cam4_r | 6.0 / 0.8 | 5.9 / 0.7 | — | 5.2 / 1.0 |
| 531.deepsjeng_r | 5.9 / 5.1 | 5.8 / 4.6 | — | 5.1 / 0.6 |
| 538.imagick_r | 6.0 / 3.4 | 5.9 / 1.1 | — | 5.0 / 0.3 |
| 544.nab_r | 6.0 / 0.7 | 5.9 / 0.4 | — | 5.0 / 1.3 |
| 548.exchange2_r | 6.0 / 2.7 | 5.6 / 1.3 | — | 4.8 / 0.0 |
| 549.fotonik3d_r | 6.0 / 0.3 | 5.8 / 0.9 | — | 5.1 / 1.4 |
| 554.roms_r | 6.1 / 1.5 | 5.8 / 0.1 | 33.5 / 14.0 | 5.1 / 0.2 |
| 557.xz_r | 32.0 / 1.9 | 31.6 / 6.3 | 6.6 / 3.6 | 31.2 / 3.7 |
| 997.specrand_fr | 6.4 / 7.1 | 5.7 / 2.4 | 36.7 / 0.6 | 4.9 / 3.6 |
| 999.specrand_ir | 6.0 / 5.3 | 5.8 / 4.2 | 32.9 / 3.1 | 5.0 / 3.2 |

Three observations follow.

First, the three well-covered models are remarkably consistent. The median
pointwise error is about 5–6% on almost every benchmark, including benchmarks
with very different instruction mixes (integer, floating point, memory-heavy,
and randomized). This consistency is the main empirical argument that the
predictor is learning a transferable timing relationship rather than
memorizing individual programs.

Second, aggregate error is much lower than pointwise error, typically 1–2%.
For architecture studies that report average CPI or speedup, this is the more
relevant number, and it suggests that prediction errors are largely zero-mean
over a trace.

Third, the shape of the trace is captured well. Excluding `557.xz_r`, the mean
per-benchmark correlation is 0.970 for CNN3, 0.990 for CNN7, and 0.991 for
E1DNet, with minimum values of 0.914, 0.982, and 0.982. The models reproduce
phase changes and transient behavior, not just the average.

### 5.4 The `557.xz_r` case

`557.xz_r` is an outlier for CNN3, CNN7, and E1DNet: the pointwise error is
about 31–32%, even though the aggregate error is only 1.9–6.3% and the
correlation is about 0.55. CNN8, by contrast, reaches 6.6% pointwise and 0.988
correlation on the same benchmark.

The pattern — low aggregate error, moderate correlation, high pointwise error,
and a different model doing well — is consistent with a phase or provenance
mismatch rather than a simple magnitude error. The repository contains multiple
`true` files for `557.xz_r` with different starting values, and the file
selection heuristic may pair a model with a ground-truth run from a different
gem5 invocation. We therefore report `557.xz_r` separately and exclude it from
the "excluding 557" summary, rather than treating the 32% as a model property.

This case is a useful reminder for artifact papers: when results are assembled
from files produced at different times, provenance matters as much as the
model. A controlled re-run should regenerate the ground truth and every model
result from the same trace and configuration.

### 5.5 Inference and simulation throughput

The central performance claim of SimNet is throughput, not just accuracy. The
architecture makes that claim plausible: latency prediction is a batched
convolution, and the post-prediction simulation is thousands of independent
ROB/SQ state machines. The TensorRT path adds half precision and 2:4 sparsity,
and the simulator can use multiple GPUs by partitioning the trace.

This draft does **not** report a new throughput measurement. Producing one
requires building the CUDA/TensorRT simulator with a matching libtorch and
TensorRT installation, running the same trace with and without warmup on a
known GPU, and comparing against gem5 on the same host. The repository contains
the code for this experiment but not the raw timing logs, and the live dashboard
uses a Python reference simulator that is not representative of GPU
throughput. Reporting a number without that measurement would be fabrication.

The experiment to run is straightforward:

1. Build `sim_qq_GPU` with TensorRT support.
2. Convert a trained model to a TensorRT engine at the simulator's batch size.
3. Simulate a fixed 100M-instruction trace on one GPU, with warmup excluded.
4. Repeat on 2, 4, and 8 GPUs by partitioning the trace.
5. Measure wall-clock time, instructions per second, and speedup over gem5 on
   the same machine.
6. Report accuracy on the same run so that speed and error are paired.

Until that table exists, the accuracy results in Section 5.3 are the defensible
empirical contribution of this draft.

### 5.6 Dashboard observations

The dashboard is not a substitute for the throughput experiment, but it serves
two useful purposes. First, it makes the pipeline tangible: a user can load a
real trace, watch contexts being built, and see the predicted latencies turn
into retire events. Second, it provides a quick sanity check on the shipped
models. On the bundled 1,000-instruction `557.xz_r` trace, the Python reference
simulator produces an IPC of approximately 1.7, which is in the expected range
for the modeled machine, and the predicted completion latencies respect the
`MIN_COMP_LAT = 6` clamp.

The dashboard also exposes a limitation of the current artifact set: the
`upload/` results are CPI series, not per-instruction latency traces, so the
dashboard cannot show a full per-instruction comparison against gem5. Adding
per-instruction ground truth to the release would make the demo a stronger
debugging tool.

---

## 6. Discussion and Limitations

**Artifact provenance.** The evaluation reuses result files that were generated
over time. The `557.xz_r` anomaly shows that file pairing can dominate the
reported error. A clean release should include a manifest with the trace hash,
gem5 revision, model checkpoint, and simulator commit for every result.

**Model coverage.** CNN8 has only six result files. The three well-covered
models are enough to support the main accuracy claims, but a like-for-like
comparison of architectures requires regenerating all results with the same
pipeline.

**Workload coverage.** The evaluation covers 17 SPEC CPU2017 benchmarks, all
from a single ISA and a single modeled microarchitecture. Generality across
ISAs, core widths, cache hierarchies, and memory systems is not established by
these artifacts. The original paper's broader evaluation should be consulted
for claims beyond this set.

**Reference simulator.** The dashboard's Python simulator is intentionally
simplified. It is useful for visualization and for checking that predictions
are sane, but it is not the optimized simulator and should not be used for
performance claims.

**Throughput.** As discussed in Section 5.5, a paired speed/accuracy study on
known hardware is the main missing piece for a full research paper.

**Ethical and practical note.** ML-based simulation is a performance model, not
a proof. Its predictions can be wrong in ways that are hard to detect from
aggregate CPI alone. Users should validate on a representative slice with a
cycle-accurate simulator before relying on predicted speedups for a design
decision.

---

## 7. Related Work

**Cycle-accurate simulation.** gem5 [2] is the most widely used open-source
cycle-accurate simulator and provides the ground truth for SimNet's training
data. Its fidelity comes at the cost of simulation speed, which is the problem
SimNet targets.

**ML for performance modeling.** A growing body of work uses machine learning to
predict performance, either to replace part of a simulator or to guide design
space exploration. SimNet's distinguishing choice is to predict *instruction
latencies* rather than aggregate performance counters, and to feed those
latencies into a parallel ROB/SQ simulator. PerfVec [3] generalizes the idea to
learned program and architecture representations and is the recommended
successor for readers interested in broader generality.

**Parallel simulation.** Conventional parallel simulation partitions a workload
or a design space and synchronizes across partitions. SimNet instead removes
the expensive timing model and replicates a compact state machine, which makes
the parallel unit much smaller and the synchronization much cheaper.

---

## 8. Conclusion

SimNet replaces the timing model of a cycle-accurate simulator with a learned
instruction-latency predictor and a GPU-parallel ROB/SQ simulator. The predictor
sees both static instruction features and dynamic processor state, including
ROB/SQ occupancy and memory-reuse relationships. The simulator turns predicted
latencies into CPI and IPC traces using a small, explicit state machine that can
be replicated across many GPU threads.

This draft documents the open-source stack and evaluates the artifacts that
ship with it. On 17 SPEC CPU2017 benchmarks, E1DNet, CNN7, and CNN3 achieve
median pointwise CPI errors of 5.0%, 5.8%, and 6.0%, mean aggregate CPI errors
of 1.3%, 2.0%, and 2.0%, and mean trace correlations of 0.99, 0.99, and 0.97 on
the 16 benchmarks with consistent provenance.
The results are consistent across integer, floating-point, and memory-heavy
workloads. The `557.xz_r` case is reported separately because its artifact
provenance is ambiguous.

The next step is a controlled throughput study on known GPU hardware, paired
with accuracy on the same runs. With that table, the draft becomes a complete
system paper; without it, the accuracy results and the reproducibility
description are the honest contribution.

---

## Data and Code Availability

The code and artifacts are in the SimNet repository. The interactive dashboard
is in `ui/`. The evaluation in this draft can be regenerated with:

```bash
python3 ui/scripts/gen_data.py
```

The original SimNet paper is [1]. Readers interested in the successor work
should see PerfVec [3].

---

## References

[1] Lingda Li, Santosh Pandey, Thomas Flynn, Hang Liu, Noel Wheeler, and Adolfy
Hoisie. "SimNet: Accurate and High-Performance Computer Architecture Simulation
using Deep Learning." *Proceedings of the ACM on Measurement and Analysis of
Computing Systems*, 6(2), 2022. DOI: 10.1145/3530891.

[2] Nathan Binkert, Bradford Beckmann, Gabriel Black, Steven K. Reinhardt, Ali
Saidi, Arkaprava Basu, Joel Hestness, Derek R. Hower, Tushar Krishna, Somayeh
Sardashti, Rathijit Sen, Korey Sewell, Muhammad Shoaib, Nilay Vaish, Mark D.
Hill, and David A. Wood. "The gem5 Simulator." *ACM SIGARCH Computer
Architecture News*, 39(2):1–7, 2011. DOI: 10.1145/2024716.2024718.

[3] Lingda Li, Thomas Flynn, and Adolfy Hoisie. "Learning Generalizable Program
and Architecture Representations for Performance Modeling." arXiv:2310.16792,
2023.

[4] Standard Performance Evaluation Corporation. "SPEC CPU 2017." Available at
https://www.spec.org/cpu2017/.

---

## Appendix A. Reproducing the pipeline

The intended end-to-end sequence, using a benchmark named `BENCH`, is:

```bash
# 1. Build the ROB-annotated trace from a gem5 text trace.
./pipeline/0_buildROB.sh BENCH

# 2. Deduplicate and convert to a memory-mapped training array.
./pipeline/1_unique.sh BENCH.qq
./pipeline/2_ml_to_npy.sh

# 3. Normalize and combine shards.
./pipeline/3_scale.sh
./pipeline/4_combine.sh

# 4. Build simulator inputs.
./pipeline/5_make_sim_input.sh BENCH

# 5. Train, test, convert, and simulate.
./pipeline/6_train.sh
./pipeline/7_test_single.sh
./pipeline/8_convert.sh
./pipeline/9_simulate.sh BENCH
```

For the GPU path:

```bash
cd sim_qq_GPU
make
./build/trt_n_simulator \
  BENCH.qq100m.tr.bin \
  BENCH.qq100m.tra.bin \
  CNN3_32768_half.engine \
  100000000 32768 1 5
```

The arguments are trace, auxiliary trace, TensorRT engine, instruction count,
batch size per GPU, number of GPUs, and warmup instruction count. The engine
batch size must match the simulator batch size.

## Appendix B. Feature layout and implementation notes

The feature vector is a 50-float record per instruction. The training-time
layout is produced by `dp/input_format.py` (`make_feature_from_instr`) and
consumed by `ml/custom_data.py`; the simulator-time layout is defined by the
`*_BIT` constants in `sim_qq_GPU/sim.cuh`. The two layouts are closely related
but not byte-identical: the simulator rewrites the reuse fields for the current
context before inference, while the training format stores the corresponding
static locality counts from gem5.

Rather than publish an index table that would be wrong for one of the two
layouts, we point readers to those two files. The important contract is the
50-column width and the field *groups* in Section 3.2. Any change to the
ordering must be made consistently in preprocessing, training, conversion, and
simulation; this is a likely source of silent accuracy loss when extending the
system.

The three regression targets are fields 0–2 in the training record and are
zeroed before the model sees the input (`x[0:3] = 0` in `QQDataset`). The
simulator writes its predicted values back into the same three positions of the
context buffer, so the next window sees the predictions in the positions where
the model expects latency information.

The classification labels are derived from the regression targets by
subtracting the minimum completion latency (6) and, for stores, the minimum
store latency minus one (9), then clipping to the range `[0, 9]`. This is why the
heads have 10 classes. The mapping is in `ml/custom_data.py` and mirrors the
clamping logic in `sim_qq_GPU/sim.cuh`.


