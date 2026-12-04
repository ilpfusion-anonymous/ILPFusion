"""Export and validate manual plans using separate exporter/runner processes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from ilpfusion.benchmark.verify_equivalence import compare_files


PLANS = ("unfused", "pattern_xla", "matmul_xla", "relu_unfused", "relu_pattern")


def run_demo(output_dir, m=4, k=16, n=8, samples=3):
    if samples < 1:
        raise ValueError("samples must be positive")
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("use an empty output directory to avoid stale validation evidence")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"passed": True, "scope": "manual execution paths; no solver or GPU cost profiling",
              "shape": {"m": m, "k": k, "n": n}, "cases": []}
    # Write a failure marker first so an interrupted suite never leaves a passing summary.
    (output_dir / "validation.json").write_text(
        json.dumps({"passed": False, "status": "incomplete"}) + "\n", encoding="utf-8")
    for sample in range(samples):
        case = output_dir / ("sample_%d" % sample)
        case.mkdir(parents=True, exist_ok=True)
        scale = (0.1, 1.0, 10.0)[sample % 3]
        with (case / "export.log").open("w") as log:
            subprocess.run([sys.executable, "-m", "ilpfusion.experiments.export_execution_demo",
                            "--output-dir", str(case), "--m", str(m), "--k", str(k), "--n", str(n),
                            "--seed", str(123 + sample), "--scale", str(scale)],
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        for plan in PLANS:
            run_dir = case / (plan + "_run")
            run_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env["XLA_FLAGS"] = "--xla_dump_to=%s --xla_dump_hlo_as_text" % (run_dir / "hlo")
            with (run_dir / "process.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "ilpfusion.benchmark.run_artifact",
                                "--manifest", str(case / (plan + ".manifest.json")),
                                "--output-dir", str(run_dir)],
                               check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            # These are actual compiled module dumps, independent of GraphDef attrs.
            if plan in {"pattern_xla", "matmul_xla"}:
                modules = sorted((run_dir / "hlo").glob("*gpu_after_optimizations.txt"))
                if not modules:
                    raise RuntimeError("no optimized GPU HLO dump for " + plan)
        comparisons = {}
        for plan, baseline in (("pattern_xla", "unfused"), ("matmul_xla", "unfused"),
                               ("relu_pattern", "relu_unfused")):
            comparisons[plan] = compare_files(case / (baseline + "_run") / "outputs.npz",
                                               case / (plan + "_run") / "outputs.npz",
                                               strict_max_abs=1e-4)
        passed = all(result["passed"] for result in comparisons.values())
        report["cases"].append({"seed": 123 + sample, "scale": scale,
                                 "passed": passed, "comparisons": comparisons})
        report["passed"] = report["passed"] and passed
    report["status"] = "completed"
    (output_dir / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    report = run_demo(args.output_dir, args.m, args.k, args.n, args.samples)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
