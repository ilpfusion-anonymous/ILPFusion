# ILPFusion

This repository contains the anonymous open-source implementation for the paper *"ILPFusion: Resolving Operator Fusion Conflicts in ML Compilers via Integer Linear Programming"* (under review).

ILPFusion jointly selects among conflicting operator fusion strategies in ML compilers.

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
## License

TensorFlow's [Apache License 2.0](LICENSE), existing third-party licenses, and attribution are retained.
