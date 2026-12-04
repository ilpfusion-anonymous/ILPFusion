"""Real GPU costs -> SCIP partition -> independently verified complete graph."""

import argparse
import json
from pathlib import Path
import subprocess
import time

from ilpfusion.benchmark.artifact import write_manifest
from ilpfusion.build_partition import build_problem
from ilpfusion.materializer.apply import materialize
from .config import ProfileConfig
from .micro_benchmarker import profile_pool


def run_pipeline(pool_path, validation_path, solver_python, output_dir, config=None, cache=None, cost_path=None):
    start = time.monotonic()
    root = Path(output_dir).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("pipeline output directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root / "pipeline.json", {"passed": False, "status": "incomplete"})
    if cost_path is None:
        costs = profile_pool(pool_path, validation_path, root / "profile", config, cache)
        if not costs["usable_for_partition"]:
            raise RuntimeError("missing original-op GPU measurements; inspect profile/costs.json")
        cost_path = root / "profile/costs.json"
    problem = build_problem(pool_path, validation_path, cost_path)
    if problem.cost_source != "nsys_gpu":
        raise ValueError("this pipeline requires real Nsight device costs")
    profile_elapsed = time.monotonic() - start
    write_manifest(root / "problem.json", problem.to_dict())
    solve_start = time.monotonic()
    with (root / "solver.log").open("w") as log:
        subprocess.run([solver_python, "-m", "ilpfusion.partition", "--problem", str(root / "problem.json"),
                        "--output", str(root / "solution.json"), "--backend", "scip"],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    solve_elapsed = time.monotonic() - solve_start
    manifest = materialize(pool_path, root / "problem.json", root / "solution.json", validation_path, root / "bundle", cost_path)
    verification = json.loads((root / "bundle/verification.json").read_text())
    solution = json.loads((root / "solution.json").read_text())
    report = {"passed": verification["passed"], "status": "completed", "cost_source": "nsys_gpu",
              "selected_ids": manifest["selected_ids"], "predicted_gpu_kernel_sum_us": manifest["predicted_cost_us"],
              "solver_status": solution["status"], "profile_evidence": problem.profile_evidence,
              "profile_and_validation_wall_s": profile_elapsed, "solve_wall_s": solve_elapsed,
              "total_wall_s": time.monotonic() - start, "verification": verification,
              "limitation": "additive isolated GPU costs; no claim of minimum end-to-end wall latency"}
    write_manifest(root / "pipeline.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--costs", help="reuse an existing evidence-backed real cost file")
    parser.add_argument("--cache")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--gpu-warmup", type=int, default=10)
    parser.add_argument("--cache-policy", choices=("hot", "flush_l2"), default="hot")
    parser.add_argument("--flush-bytes", type=int, default=0)
    args = parser.parse_args()
    report = run_pipeline(args.pool, args.validation, args.solver_python, args.output_dir,
                          ProfileConfig(args.iterations, args.warmup, args.gpu_warmup, args.cache_policy, args.flush_bytes),
                          args.cache, args.costs)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
