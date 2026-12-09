# ILPFusion

This repository contains the anonymous open-source implementation for the paper *"ILPFusion: Resolving Operator Fusion Conflicts in ML Compilers via Integer Linear Programming"* (under review).

ILPFusion jointly selects among conflicting operator fusion strategies in ML compilers.

The current code provides the mixed-cover planner, exported manual GraphDef
plans, and generic static GraphDef analysis with M/N/K candidate enumeration.
Isolated candidates use existing `_FusedMatMul` and explicit XLA functions and
have fresh-process GPU validation. Schema v2 partition planning now includes
cycle cuts and solver-driven full-graph materialization with mock or real Nsight
GPU costs. A fixed-batch small DLRM now runs through both a TF Grappler+auto-JIT
base compiler and ILPFusion, with paired whole-model performance measurements.
Broader model evaluation and same-backend selector ablations remain future work. See the
[revised implementation plan (中文)](ilpfusion/IMPLEMENTATION_PLAN.zh-CN.md).

## Core Principle

1. **ILP-Graph Modeling:** Original operators, fixed-pattern fusion candidates, and memory-intensive instruction fusion candidates are represented as a weighted bipartite graph (**ILP-Graph**), where candidate weights are measured GPU execution times.
2. **Global Optimization:** The planner minimizes total execution cost (`Σ cost_us × selected`) via Integer Linear Programming under mixed coverage constraints:
   - Every original operator must be covered (`x + P + I >= 1`).
   - Fixed-pattern fusions are mutually exclusive (`P <= 1`, and selecting a pattern excludes overlapping candidates).
   - Instruction fusion candidates may overlap to allow recomputation when no pattern covers the operator (`x + I <= (instruction_count(r) + 1) * (1 - P)`).

## Installation (Docker)

Build a lightweight container with Python 3.10 and the SCIP solver (`PySCIPOpt`):

```bash
docker build -t ilpfusion -f - . <<'EOF'
FROM python:3.10-slim
WORKDIR /workspace
COPY ilpfusion/requirements-solver.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements-solver.txt
```
## Usage
Mount the repository into the container and run the unit tests or planner CLI:

1. Run Unit Tests
```Bash
docker run --rm -v "$PWD":/workspace ilpfusion \
  python3 -m unittest discover -s ilpfusion/tests -v
```
2. Run the Planner
Using the SCIP solver (recommended):

```Bash
mkdir -p /tmp/ilpfusion-demo
docker run --rm -v "$PWD":/workspace -v /tmp/ilpfusion-demo:/out ilpfusion \
  python3 -m ilpfusion.planner \
    --problem ilpfusion/examples/toy_problem.json \
    --backend scip \
    --output /out/selection-scip.json
cat /tmp/ilpfusion-demo/selection-scip.json
```
Using the built-in exhaustive solver (small tests, ≤ 20 candidates, no SCIP required):

```Bash
docker run --rm -v "$PWD":/workspace -v /tmp/ilpfusion-demo:/out python:3.10-slim \
  python3 -m ilpfusion.planner \
    --problem ilpfusion/examples/toy_problem.json \
    --backend exhaustive \
    --output /out/selection.json
cat /tmp/ilpfusion-demo/selection.json
```
## Execution milestone 1: exported manual plans

The toy exporter implements the revised plan's first step before generic graph
analysis or solver integration. For `MatMul → BiasAdd → Sigmoid → Mul`, it exports
all-original execution, `N1+K2` (fused MatMul+BiasAdd, XLA Sigmoid+Mul), and
`M+K1` (original MatMul, XLA BiasAdd+Sigmoid+Mul). A second graph checks the
MatMul+BiasAdd+Relu pattern. Shapes are configurable, static and FP32.

Each plan includes a binary GraphDef and a versioned execution manifest with
graph/feed SHA256, static feed ABI, full output ports, original-to-exported fetch
mapping, execution units and the required runtime configuration. This manifest
schema is separate from planner problem schema v1. The function body is included
in `GraphDef.library.function`; no exporter-process registry is needed at reload.
These are hand-written plans, not solutions from the planner.

Use an installed CUDA TensorFlow 2.12.x from **outside this TensorFlow source
tree**. The existing build container can run a copy of just the ILPFusion package:

```bash
docker exec tf212-build mkdir -p /tmp/ilpfusion-step1
docker cp ilpfusion tf212-build:/tmp/ilpfusion-step1/
docker exec -w /tmp/ilpfusion-step1 tf212-build \
  python3 -m ilpfusion.experiments.run_execution_demo \
  --output-dir /tmp/ilpfusion-execution-demo
```

Choose an empty output directory for each run. The default suite checks three
random seeds at input scales 0.1, 1 and 10. Each export and each plan execution
runs in its own Python process. It checks all outputs with `atol=rtol=1e-4` plus
strict `max_abs < 1e-4`, and rejects nonfinite outputs or shape/dtype changes.
Outer auto-JIT, meta optimization, TF32 and soft placement are disabled. Saved
partition graphs must retain each execution unit on GPU; XLA plans must also
produce optimized GPU HLO dumps. Compilation and warmup precede wall timing.

The output contains `validation.json`, `.pb`, `.manifest.json`, input/output NPZ,
per-process logs, partition graphs, HLO dumps and `run.json`. Wall samples are
diagnostic only: `gpu_time_us` stays null because this runner does not measure
device trace metrics; use milestone 4 for GPU costs. This demo makes no speedup
claim. The `.pb` still compiles on
first execution; it does not contain portable precompiled GPU binaries.

To export only, or to reload one exported plan independently:

```bash
docker exec -w /tmp/ilpfusion-step1 tf212-build \
  python3 -m ilpfusion.experiments.export_execution_demo \
  --output-dir /tmp/ilpfusion-manual --m 4 --k 16 --n 8
docker exec -w /tmp/ilpfusion-step1 tf212-build \
  python3 -m ilpfusion.benchmark.run_artifact \
  --manifest /tmp/ilpfusion-manual/pattern_xla.manifest.json \
  --output-dir /tmp/ilpfusion-manual/pattern_xla_run
```

Run the regression suite including the independent-process GPU checks:

```bash
docker exec -w /tmp/ilpfusion-step1 -e ILPFUSION_GPU_TESTS=1 tf212-build \
  python3 -m unittest discover -s ilpfusion/tests -v
```

GPU tests are opt-in; pure manifest and planner tests work without TensorFlow or
NumPy. The GPU tests also check refusal of changed shapes and missing exported
FunctionDefs. Milestone 2 below adds graph analysis and candidate generation;
schema v2 planning/materialization and real device profiling are described below.
Comparative evaluation follows.
Testing against the container's installed TF does not establish binary identity
with this source checkout.

## Candidate milestone 2: static GraphDef analysis and M/N/K enumeration

`graph/analysis.py` prunes from explicit fetch tensor ports and specializes
Placeholder shapes from representative NPZ feeds. Analysis and enumeration copy
the source protobuf. `Identity` and `IdentityN` become port-aware tensor aliases,
including fetch mappings, and have no billed execution unit. Placeholder and
Const are supply nodes. Supported computation includes MatMul, BiasAdd, Add,
AddV2, Sub, Mul, Relu, Sigmoid, Tanh, GatherV2, Pack, Reshape, ConcatV2 and
BatchMatMulV2. Computation payloads/outputs remain FP32; int32/int64 inputs and
Consts support category IDs and shape/index metadata. Gather/concat axes and
reshape shapes must be frozen integer Consts, and Gather batch_dims must be 0.
Control edges, unknown/zero dimensions, unsupported dtypes/ops, colocation,
preexisting XLA annotations and explicit nonlocal/GPU:1 placement are rejected.
Missing placement is specialized to GPU:0. Feeds must exactly match reachable
Placeholder:0 tensors; arbitrary intermediate feeds are not supported.

M candidates preserve original node attributes. N candidates match
MatMul+BiasAdd and MatMul+BiasAdd+Relu with rank, bias, layout and transpose
checks. An intermediate tensor with external consumers or a user fetch blocks
its elimination. Both overlapping N patterns are retained when legal. K uses
bounded backward elementwise expansion, size/boundary snapshots and two views:
one crosses pattern boundaries, the other treats pattern nodes as barriers.
Each candidate records every live-in/out, including fetched/shared intermediate
results. Individual contractions that create dependency cycles are filtered.
The quotient-graph helper also detects cycles among multiple units; milestone 3
below implements solver cycle cuts.

`candidates/export.py` exports an **unweighted candidate pool** in its own v1
schema (`candidate_pool_schema_version`, not the planner's `schema_version`).
`pool.json` references graph/context/feeds digests, `analysis.json`, per-candidate
JSON descriptors and isolated GraphDefs. JSON paths are relative to the pool
directory. Constants at candidate boundaries are explicit arguments for every
backend. K's primitive-only FunctionDef returns all live-outs through separate
ports. Candidate IDs include the specialized graph/ABI/backend recipe; changing
constants or fetch boundaries changes the identities. Repeated export is
deterministic. Discovered candidates have `validation_status="unvalidated"`,
`selectable=false`, and `cost_us=null`; they cannot be passed to the weighted
planner. GPU compilation and numerical checking do not supply a measured cost.

The existing `CandidateGenerator` protocol is implemented by
`candidates.tensorflow_generator.TensorFlowCandidateGenerator`, whose
`generate(GraphSpec(...))` method returns `CandidateSpec` objects pointing to
the exported descriptors. Its output directory must be empty.

To enumerate candidates from the milestone 1 original toy (or another supported
frozen graph), copy the current package and run:

```bash
docker exec tf212-build mkdir -p /tmp/ilpfusion-step2
docker cp ilpfusion tf212-build:/tmp/ilpfusion-step2/
docker exec -w /tmp/ilpfusion-step2 tf212-build \
  python3 -m ilpfusion.candidates.export \
  --graph /tmp/ilpfusion-manual/unfused.pb \
  --feeds /tmp/ilpfusion-manual/feeds.npz --fetch out:0 \
  --max-nodes 8 --max-per-seed 8 --output-dir /tmp/ilpfusion-candidate-pool
```

The default toy produces 4 M, 1 N and 3 K, including the conflict K
`{BiasAdd,Sigmoid,Mul}` and the compatible residual K `{Sigmoid,Mul}`. Repeat
`--fetch` for multiple model outputs. Use an empty directory for every export.
Analysis/export needs installed TF 2.12 and NumPy, but does not execute the
model. The following optional small-graph correctness probe samples intermediate
values, executes each artifact in a new GPU process, checks all outputs and
retains partition/HLO evidence. It is separate from performance profiling:

```bash
docker exec -w /tmp/ilpfusion-step2 tf212-build \
  python3 -m ilpfusion.experiments.validate_candidates \
  --pool /tmp/ilpfusion-candidate-pool/pool.json \
  --output-dir /tmp/ilpfusion-candidate-validation
docker exec -w /tmp/ilpfusion-step2 \
  -e ILPFUSION_TF_TESTS=1 -e ILPFUSION_GPU_TESTS=1 tf212-build \
  python3 -m unittest discover -s ilpfusion/tests -v
```

Validation writes a separate `validation.json` and keeps the unweighted pool
unchanged. It reports failures per candidate and exits unsuccessfully if any
requested candidate fails. `--candidate ID` may be repeated to restrict the
probe. Tests cover constant binding, alias fetches, three-output XLA functions,
unsupported graph semantics, deterministic export and both individual/joint
contraction cycles. No TensorFlow C++ source changes or rebuild are required.

## Partition milestone 3: SCIP selection and complete GraphDef export

`partition.py` implements a separate **schema v2** with
`coverage_mode="partition"`; the v1 mixed-cover planner and its API keep their
original meaning. Every compute node has exactly one selected execution unit.
Original tensor dependencies determine the quotient graph. A cyclic SCIP
incumbent produces a cut `sum(selected cycle variables) <= cycle size - 1`, and
the solver runs again within the overall time budget. A valid original-only
partition is the fallback. Results record status, selected IDs, predicted cost,
bound, gap, time budget, elapsed time, cuts and provenance digests. A time limit
or fallback is never labeled optimal.

`build_partition.py` binds a digest-checked pool, its matching backend validation
report, and an explicit mock cost file to a v2 problem. Failed fused candidates
are filtered; every original candidate must have passed. Costs must be finite
and positive except verified original Reshape views, whose measured GPU cost
may be zero. `cost_source="mock"` exercises selection without pretending to be
GPU measurements and supplies exactly the validated IDs. The real
`cost_source="nsys_gpu"` path below requires device trace evidence for each
weighted candidate. The original unweighted pool stays unchanged.

`materializer/apply.py` checks the problem/solution/pool/validation digests,
candidate identity, exact coverage, source boundaries and quotient acyclicity.
It copies each selected artifact's execution node and FunctionDefs, reconnects
all external inputs/outputs by full tensor port, preserves shared Const and
Placeholder supplies, and records the original-to-exported fetch mapping. It
never rewrites the source protobuf in place. Selected native/pattern units get
`_XlaCompile=false`; outer JIT and Grappler remain disabled by the common runner.

Exported bundles include `optimized.pb`, `manifest.json`, NPZ feeds, the problem
and solution, backend validation evidence, and `verification.json`. Export
automatically runs reference and optimized graphs in separate Python processes,
checks all outputs with the strict numerical criteria, checks partition/device
boundaries and requires GPU HLO dumps for every selected explicit XLA function.
An interrupted or failed export keeps `verification.json` false/incomplete.
The bundle can be reloaded with `benchmark.run_artifact` without the candidate
pool or the original exporter's function registry.

### Separate TensorFlow and SCIP Python environments

The provided `/opt/scip-env` has PySCIPOpt but no TensorFlow. Use it for the
JSON-only build/solve stages, and the container's installed TF 2.12 Python for
graph generation, validation and execution. There is no need to install TF into
the solver venv. This command verifies both the original and v2 SCIP planners:

```bash
docker exec tf212-build mkdir -p /tmp/ilpfusion-stage3
docker cp ilpfusion tf212-build:/tmp/ilpfusion-stage3/
docker exec -w /tmp/ilpfusion-stage3 tf212-build bash -lc \
  'source /opt/scip-env/bin/activate && python -m unittest ilpfusion.tests.test_planner ilpfusion.tests.test_partition.PartitionTest -v'
```

Run the complete mock-cost demonstration with both interpreters:

```bash
docker exec -w /tmp/ilpfusion-stage3 tf212-build \
  python3 -m ilpfusion.experiments.run_partition_demo \
  --solver-python /opt/scip-env/bin/python \
  --output-dir /tmp/ilpfusion-partition-demo
```

Use a new/empty output directory. The demo generates one common pool for a graph
with a Const bias, IdentityN port aliases and four model outputs. It validates
the candidates, then tests three mock cost configurations favoring N+K, M+K and
all-M respectively. Each is really solved by SCIP and exported with independent
GPU verification. `demo.json` records the outcomes; each scenario directory
contains `problem.json`, `solution.json` and a standalone `bundle/`. These mock
objectives are not hardware latency or performance gains.

For an existing pool, the stages can also be run independently:

```bash
docker exec -w /tmp/ilpfusion-stage3 tf212-build /opt/scip-env/bin/python \
  -m ilpfusion.build_partition --pool /path/to/pool.json \
  --validation /path/to/validation.json --costs /path/to/mock_costs.json \
  --output /path/to/problem.json
docker exec -w /tmp/ilpfusion-stage3 tf212-build /opt/scip-env/bin/python \
  -m ilpfusion.partition --problem /path/to/problem.json \
  --backend scip --time-limit 60 --output /path/to/solution.json
docker exec -w /tmp/ilpfusion-stage3 tf212-build python3 \
  -m ilpfusion.materializer.apply --pool /path/to/pool.json \
  --validation /path/to/validation.json --problem /path/to/problem.json \
  --solution /path/to/solution.json --output-dir /path/to/new_bundle
```

The mock-cost JSON has `cost_source: "mock"` and a `costs_us` mapping from each
validated candidate ID to its positive cost. No costs are inferred from wall
time. GPU integration tests can use the separate solver executable explicitly:

```bash
docker exec -w /tmp/ilpfusion-stage3 \
  -e ILPFUSION_TF_TESTS=1 -e ILPFUSION_GPU_TESTS=1 \
  -e ILPFUSION_SCIP_PYTHON=/opt/scip-env/bin/python tf212-build \
  python3 -m unittest discover -s ilpfusion/tests -v
```

SCIP-only unit tests run in the solver venv; TF-only tests run in the GPU Python.
The integration test crosses both environments through JSON files. Real device
weights are implemented below; selector comparisons using the same backends
and execution configuration remain evaluation work.

## Profiling milestone 4: individual GPU operators and real solver costs

`profiler/micro_benchmarker.py` profiles a single original operator (M), a
specified candidate, or every available M/N/K artifact. It uses Nsight Systems
CUDA/NVTX tracing with CPU sampling disabled. This needs installed CUDA TF 2.12,
`nsys` on PATH, CUDA runtime/NVTX libraries and `nvidia-smi`; the existing
`tf212-build` container supplies them. The SCIP venv still needs no TensorFlow.

Boundary values are sampled from the normalized original graph one candidate
at a time. Sampling is not timed. The profiler executes the same saved artifact
and static ABI used by validation/materialization, checks numeric equivalence
and GPU partition boundaries, warms the GPU with 1024x1024 MatMuls, and warms
the actual candidate to exclude compilation/autotune. Boundary arrays are
uploaded once and retained as GPU TensorHandles. `GetSessionTensor` readers bind
those buffers by reference to the original Placeholder ABI without changing
candidate operations, avoiding the extra DtoD copies that ordinary TensorHandle
feeds can trigger. Only then does it call
`cudaProfilerStart`. Every sample has a unique NVTX range around synchronized
execution; profiling ends with `cudaProfilerStop`.

The weight metric is **`median_gpu_kernel_sum_us`**: for each sample, sum actual
CUDA kernel durations in the Nsight SQLite trace, then take the median across
samples. Multiple kernels and streams are supported. Each sample separately
records GPU execution span, NVTX wall range, kernel count and kernel names;
dispersion includes standard deviation and median absolute deviation. Kernel
sum, GPU span and wall latency are distinct. H2D/DtoH transfers and host
scheduling are not GPU kernel weights. Incomplete/overlapping ranges,
boundary-crossing kernels or CPU fallback make a measurement unusable. Missing
kernels are rejected except for explicitly declared original Reshape views:
their synchronized NVTX samples and numeric/placement checks justify a zero
GPU-kernel cost. V1 mixed-cover still requires strictly positive costs. Wall
time is never substituted and views are never assigned an arbitrary positive
cost. Their CPU scheduling overhead remains visible in whole-model latency.

Two cache policies are available:

- `hot` (default) means no explicit cache flush; timed inputs reuse persistent
  GPU tensors through the artifact's original feed ABI.
- `flush_l2` traverses a separate GPU variable before every timed sample. The
  buffer defaults to `max(16 MiB, 2 * measured L2 size)` and must exceed L2.
  A scalar reduction plus device synchronization completes the traversal after
  inputs are already resident and before the sample starts. There is no repeated
  input upload to undo the flush. Flush kernels have separate NVTX ranges and are excluded
  from the weight. The size and policy are recorded; traversal is not a claim
  that all hardware cache states become identical.

Default settings are 10 GPU warmup MatMuls, 20 candidate warmups and 30 timed
samples. Compilation, warmup, sampling and flushing are excluded from weights.
Costs are noisy isolated measurements, not exact end-to-end latency estimates.

To profile one original operator from an already validated pool:

```bash
docker exec tf212-build mkdir -p /tmp/ilpfusion-profiling
docker cp ilpfusion tf212-build:/tmp/ilpfusion-profiling/
docker exec -w /tmp/ilpfusion-profiling tf212-build python3 \
  -m ilpfusion.profiler.micro_benchmarker \
  --pool /tmp/ilpfusion-candidate-pool/pool.json \
  --validation /tmp/ilpfusion-candidate-validation/validation.json \
  --op-name mm --iterations 30 --cache-policy hot \
  --cache /tmp/ilpfusion-cost-cache.sqlite --output-dir /tmp/ilpfusion-mm-profile
```

`--op-name` identifies a compute-node name and selects its unique M. Alternatively
repeat `--candidate ID`, or omit both filters to profile all available M/N/K.
Use `--cache-policy flush_l2` and optionally `--flush-bytes` to change the policy.
Every output directory must be new or empty. A single-op report is useful on its
own but cannot form a complete partition problem until all M costs are present.

Outputs include `costs.json`, sampled NPZ inputs/references, per-candidate
`result.json`, worker/partition evidence, `.nsys-rep` reports and `.sqlite` traces.
`costs.json` uses its own schema and binds the pool, input/validation digests,
GPU UUID/driver/L2, CUDA/TF/build/binary identity, precision, compiler environment,
Nsight version, profiling implementation and measurement configuration. Cost
cache keys additionally bind candidate graph/ABI and actual input-value digests.
`cost_cache.py` indexes successful measurement directories in SQLite. Cache hits
verify all evidence digests and recompute metrics from the trace; modified or
missing files invalidate the entry. Policies/configurations never share costs.

To profile all candidates, solve with the SCIP venv and export a verified graph
in one command:

```bash
docker exec -w /tmp/ilpfusion-profiling tf212-build python3 \
  -m ilpfusion.profiler.pipeline \
  --pool /tmp/ilpfusion-candidate-pool/pool.json \
  --validation /tmp/ilpfusion-candidate-validation/validation.json \
  --solver-python /opt/scip-env/bin/python \
  --iterations 30 --cache-policy hot --cache /tmp/ilpfusion-cost-cache.sqlite \
  --output-dir /tmp/ilpfusion-real-plan
```

The pipeline writes real costs, a weighted v2 `problem.json`, SCIP
`solution.json`, a complete `bundle/`, and `pipeline.json`. To reuse an existing
real report, pass `--costs /path/to/profile/costs.json`. Failed fused candidates
are excluded; every original M needs a valid device measurement (including an
explicit zero-work trace for views), so a
safe all-M fallback remains possible. Profiling records per-candidate failures
and `usable_for_partition`. The CLI fails when required M costs are missing;
an explicitly requested single-candidate failure also fails its CLI command.

`build_partition.py` rechecks report/trace digests, hardware/configuration
context, candidate identities and trace medians before admitting real weights.
The v2 problem binds this evidence, and `materializer.apply --costs COST_FILE`
rechecks it again. Real bundles copy the cost report and raw measurement
evidence under `bundle/profiling/`. The existing mock mode and old v2 mock
problem digests remain compatible. Synthetic costs cannot claim real evidence.

GPU profiling integration tests exercise all M/N/K, cache hits, flush isolation,
trace/weight tampering, the separate SCIP interpreter and final graph reload:

```bash
docker exec -w /tmp/ilpfusion-profiling \
  -e ILPFUSION_PROFILE_TESTS=1 \
  -e ILPFUSION_SCIP_PYTHON=/opt/scip-env/bin/python tf212-build \
  python3 -m unittest ilpfusion.tests.test_profiler -v
```

The additive minimum is optimal for the enumerated candidates and measured
kernel-sum weights. It is not a proof of minimum complete-graph wall latency:
dispatch, transfers, inter-unit cache behavior and profiling overhead still
require end-to-end evaluation. The runtime's wall diagnostics do not establish
a speedup. Preserve traces and inspect dispersion when comparing experiments.

## DLRM milestone 5: complete recommendation inference and compiler comparison

`examples/export_dlrm.py` exports an untrained synthetic DLRM with a fixed batch
(default 128), 13 dense features, four categorical features with one integer ID
per example, tables of 128/192/256/320 rows and embedding dimension 16. Its
bottom MLP is 13→32→16. It stacks the dense/embedding vectors, computes all
pairwise dot products via BatchMatMulV2, selects the ten strict lower-triangle
interactions, concatenates them with the bottom MLP output, and runs a
26→32→1 top MLP with sigmoid. Tables/weights are frozen Consts. Export includes
an independent NumPy forward reference; it makes no trained-model accuracy or
production/Criteo throughput claim.

`graph/semantics.py` specifies the native-op contract. Gather indices may be
int32/int64; Gather/Concat axes and Reshape shapes are static integer metadata.
Isolated native artifacts retain positional input references, including a
BatchMatMul using the same tensor twice. Data/index arguments stay on GPU;
HostMemory axis/shape arguments use CPU placeholders/session tensors.
`profiler/shape_tracer.py` records these placements. Reshape has backend
`tf_view`; a zero-kernel Nsight trace is admitted only with matching explicit
view semantics, placement and numeric validation. Every compute node still
has a unique selected owner and a materialized execution unit.

`benchmark/runtime.py` now has explicit modes:

- `base_compiler`: the installed TF 2.12 Grappler/remapping pipeline plus
  auto-JIT level 2, minimum cluster size 2, optimizer L1. Actual partition
  graphs and HLO dumps show which clustering occurred.
- `ilpfusion`: disable automatic rewrites/outer JIT to preserve the chosen
  partition; selected K functions still compile explicitly. `unfused` uses the
  strict runtime with the original graph.

Both modes disable TF32, use the same GPU and inputs, and prohibit soft CPU
fallback. Host-memory integer metadata is part of the supported ABI. These
are separate processes because TF/XLA startup flags are process-wide.

`benchmark/model_worker.py` loads a complete model or optimized manifest and
binds resident GPU input buffers. Compilation, uploads and warmup are excluded;
wall samples include Session.run dispatch, output DtoH and device synchronization.
`benchmark/compare.py` alternates base→ILP and ILP→base across four rounds, each
with 30 warmups and 300 unprofiled wall samples. It separately runs Nsight with
30 samples per mode to record kernel sum, span and kernel counts. Every run
compares against the NumPy reference. Raw samples, configuration, partitions,
HLO, reports and environment information are retained.

Run the entire experiment from a fresh/empty output directory:

```bash
docker exec tf212-build mkdir -p /tmp/ilpfusion-dlrm
docker cp ilpfusion tf212-build:/tmp/ilpfusion-dlrm/
docker exec -w /tmp/ilpfusion-dlrm tf212-build python3 \
  -m ilpfusion.experiments.run_dlrm \
  --solver-python /opt/scip-env/bin/python --batch 128 \
  --profile-iterations 30 --rounds 4 --benchmark-iterations 300 \
  --trace-iterations 30 --output-dir /tmp/dlrm-experiment
```

`run_dlrm.py` performs export, candidate generation, all-candidate numeric/GPU
validation, real profiling, SCIP solving, graph materialization and paired
benchmarking. `--prepared DIR` can reuse a checked `model/`, `pool/` and
`validation/` from an earlier preparation; model/feed digests must match. The
default example has 21 M, 7 N and 4 K. K enumeration currently remains limited
to elementwise subgraphs; Gather/Pack/interaction ops have native M coverage.

Outputs include `model/`, `pool/`, `validation/`, `plan/profile/costs.json`,
`plan/problem.json`, `plan/solution.json`, the complete `plan/bundle/`, and
`comparison/` with per-round outputs, raw wall samples and independent device
traces. `experiment.json` is the top-level report. Pipeline failures leave an
incomplete/false report rather than a success marker.

Observed on 2026-12-07 in the existing TF 2.12 GPU container, batch 128, synthetic
seed 2026 (four alternating rounds; medians of round medians):

| Metric | Base compiler | ILPFusion |
| --- | ---: | ---: |
| Unprofiled complete inference wall latency | 2.160 ms | 3.154 ms |
| Throughput | 59,256 examples/s | 40,589 examples/s |
| Nsight GPU kernel sum | 31.518 µs | 47.137 µs |
| Nsight GPU span | 254.051 µs | 1,751.753 µs |
| GPU kernels per inference | 11 | 21 |
| Max absolute error vs NumPy | 1.19e-7 | 1.19e-7 |

This run is a **slowdown**: base/ILP wall speedup 0.685×, ILP latency +46.0%.
All four paired round ratios were below one (0.616, 0.940, 0.708, 0.629).
Base formed one XLA cluster; ILP selected 13 original units plus four
elementwise K functions, with no N. The isolated-cost sum predicted the ILP
whole-graph GPU kernel sum within 0.14%, but that does not predict wall latency
or match the base compiler's larger fusion space. The increased kernel count
and long GPU span are consistent with fragmented execution/dispatch overhead.
This comparison includes different compilation boundaries and backends, so it
does not isolate the value of ILP selection. Same-backend pattern-first
ablation, wider K candidates and end-to-end cost calibration remain future work.

These are measurements of this small example and machine, not a universal DLRM
performance claim. Re-run the command to reproduce distributions on another
machine. `tests/test_dlrm.py` covers architecture, integer/static metadata,
duplicate operands, explicit runtime differences and zero-cost view admission;
the CLI experiment is the complete GPU performance acceptance path.

## Paper benchmark scripts for DLRM, DSIN, and BERT

The six entry points compare `base_compiler` with `ilpfusion_embedding_xla`.
The base path loads the original GraphDef and runs TensorFlow Grappler and XLA
auto-JIT. The ILPFusion path measures candidates, solves and materializes a
batch-specific plan, then enables auto-JIT for the model's selected embedding
lookup and combine regions. Each pair uses the same input data and checks its
outputs against an independent NumPy reference.

The DLRM presets use the mean-pooled DLRMOriginal graph with random Dense bias
and explicit inference BatchNorm, including the frozen parameter set used in the
batch-128 experiment. DSIN is a synthetic fixed-shape implementation of the
[IJCAI 2019 architecture](https://www.ijcai.org/Proceedings/2019/0319) with three
pre-segmented sessions of eight events, two attention heads, a statically
unrolled bidirectional LSTM, and target-conditioned interest pooling. The two
batch presets for each model share frozen model parameters. The DSIN preset
uses synthetic inputs and weights. Its timing depends on this workload's
dimensions and graph representation.

The BERT presets use the [BERT-Base architecture](https://github.com/google-research/bert)
with 12 encoder layers, hidden size 768, 12 attention heads, and sequence length
128. They use the same frozen synthetic weights at batch 1 and batch 16 and
validate both the last hidden states and the pooled CLS output. The targeted
XLA region covers the token, segment, and position lookups and their
embedding sum (`GatherV2 → Pack → Sum`). Each exported BERT GraphDef is
about 418 MiB. A full benchmark also writes candidate inputs and traces.

From the repository root, copy the package into the existing `tf212-build`
container. The container needs TensorFlow 2.12.x with CUDA, `nsys` on `PATH`,
and `/opt/scip-env/bin/python` with `pyscipopt` installed.

```bash
docker exec tf212-build mkdir -p /tmp/ilpfusion-paper
docker cp ilpfusion tf212-build:/tmp/ilpfusion-paper/

run_paper_case() {
  docker exec -w /tmp/ilpfusion-paper tf212-build \
    bash "ilpfusion/experiments/paper/$1.sh" \
    --solver-python /opt/scip-env/bin/python \
    --output-dir "/tmp/$1" \
    --profile-iterations 5 --rounds 4 \
    --benchmark-iterations 300 --trace-iterations 10
}

run_paper_case run_dlrm_b64
run_paper_case run_dlrm_b1024
run_paper_case run_dsin_b64
run_paper_case run_dsin_b1024
run_paper_case run_bert_b1
run_paper_case run_bert_b16
```

In a configured local environment, run the same shell script from the
repository root with the corresponding options. Use a fresh or empty
`--output-dir` for each run. Candidate profiling and solving happen before
steady-state latency measurement.

Each output directory contains `experiment.json` and
`comparison/comparison.json`. Read `summary.base_compiler.median_wall_us`
and `summary.ilpfusion_embedding_xla.median_wall_us` for batch latency, or
`wall_speedup_base_over_embedding_xla` for their ratio. Each run also saves the
original model graph in `model/`, the ILPFusion plan in `plan/`, the graph
annotated for targeted XLA in `comparison/embedding_bundle/`, and Nsight reports
and HLO dumps in `comparison/trace_*/`.

## License

TensorFlow's [Apache License 2.0](LICENSE), existing third-party licenses, and attribution are retained.
