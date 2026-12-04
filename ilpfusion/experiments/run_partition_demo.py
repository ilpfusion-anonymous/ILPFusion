"""JSON-only handoff between TF Python and SCIP Python, using mock costs.

All three scenarios use the same candidate pool, artifacts and runtime. They
exercise N+K, M+K and all-M outcomes, not GPU latency or a speedup comparison.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys


def run_demo(directory, solver_python, tf_python=None):
    tf_python = tf_python or sys.executable
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("demo output directory must be empty")
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "demo.json"
    report_path.write_text(json.dumps({"passed": False, "status": "incomplete"}) + "\n")

    def command(python, module, arguments, log_name):
        with (directory / log_name).open("w") as log:
            subprocess.run([python, "-m", module] + [str(value) for value in arguments],
                           check=True, stdout=log, stderr=subprocess.STDOUT)

    command(tf_python, "ilpfusion.experiments.export_partition_toy", ["--output-dir", directory / "model"], "export.log")
    specification = json.loads((directory / "model/model.json").read_text())
    arguments = ["--graph", directory / "model/source.pb", "--feeds", directory / "model/feeds.npz",
                 "--output-dir", directory / "pool"]
    for fetch in specification["fetches"]:
        arguments += ["--fetch", fetch]
    command(tf_python, "ilpfusion.candidates.export", arguments, "enumerate.log")
    command(tf_python, "ilpfusion.experiments.validate_candidates",
            ["--pool", directory / "pool/pool.json", "--output-dir", directory / "validation"], "candidates.log")
    pool = json.loads((directory / "pool/pool.json").read_text())
    report = {"passed": True, "status": "completed", "cost_source": "mock",
              "scope": "correctness; no measured performance claims", "scenarios": []}
    for scenario in ("pattern_xla", "matmul_xla", "unfused"):
        costs = {}
        for record in pool["candidates"]:
            covers = set(record["covers"])
            if scenario == "pattern_xla":
                value = 10.0 if record["kind"] == "original" else 20.0
                if record["kind"] == "pattern":
                    value = 3.0
                elif covers == {"sigmoid", "out"}:
                    value = 2.0
            elif scenario == "matmul_xla":
                value = 1.0 if covers == {"mm"} else 20.0
                if record["kind"] == "instruction" and covers == {"bias", "sigmoid", "out"}:
                    value = 2.0
            else:
                value = 1.0 if record["kind"] == "original" else 20.0
            costs[record["id"]] = value
        case = directory / scenario
        case.mkdir()
        (case / "costs.json").write_text(json.dumps({"cost_source": "mock", "costs_us": costs}, indent=2) + "\n")
        command(solver_python, "ilpfusion.build_partition",
                ["--pool", directory / "pool/pool.json", "--validation", directory / "validation/validation.json",
                 "--costs", case / "costs.json", "--output", case / "problem.json"], scenario + "_build.log")
        command(solver_python, "ilpfusion.partition", ["--problem", case / "problem.json", "--backend", "scip",
                                                        "--output", case / "solution.json"], scenario + "_solve.log")
        command(tf_python, "ilpfusion.materializer.apply",
                ["--pool", directory / "pool/pool.json", "--validation", directory / "validation/validation.json",
                 "--problem", case / "problem.json", "--solution", case / "solution.json",
                 "--output-dir", case / "bundle"], scenario + "_materialize.log")
        solution = json.loads((case / "solution.json").read_text())
        verification = json.loads((case / "bundle/verification.json").read_text())
        kinds = sorted(record["kind"] for record in pool["candidates"] if record["id"] in solution["selected_ids"])
        expected = {"pattern_xla": ["instruction", "pattern"], "matmul_xla": ["instruction", "original"],
                    "unfused": ["original"] * 4}[scenario]
        passed = verification["passed"] and solution["status"] == "optimal" and kinds == expected
        report["scenarios"].append({"name": scenario, "passed": passed, "selected_kinds": kinds,
                                    "predicted_mock_cost_us": solution["predicted_cost_us"],
                                    "verification": verification})
        report["passed"] = report["passed"] and passed
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--solver-python", required=True)
    parser.add_argument("--tf-python", default=sys.executable)
    args = parser.parse_args()
    report = run_demo(args.output_dir, args.solver_python, args.tf_python)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
