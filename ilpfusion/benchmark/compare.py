"""Compare base compiler, ILPFusion and optional post-ILPFusion auto-JIT."""

import argparse
from itertools import permutations
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from ilpfusion.benchmark.artifact import read_manifest, sha256, write_manifest
from ilpfusion.benchmark.post_xla import enable_embedding_auto_jit
from ilpfusion.benchmark.verify_equivalence import compare_files
from ilpfusion.profiler.trace import summarize_trace


def compare(model_dir, manifest_path, output_dir, rounds=4, iterations=300, warmup=30, trace_iterations=30,
            *, include_post_xla=False, include_embedding_xla=False, embedding_xla_only=False):
    if rounds < 2 or iterations < 3 or trace_iterations < 3:
        raise ValueError("at least two rounds and three samples required")
    model_dir, root = Path(model_dir).resolve(), Path(output_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    model = json.loads((model_dir / "model.json").read_text())
    manifest = read_manifest(manifest_path)
    if sha256(model_dir / "feeds.npz") != manifest["feeds"]["sha256"]:
        raise ValueError("comparison inputs differ")
    if ((include_post_xla or include_embedding_xla or embedding_xla_only)
            and sha256(model_dir / "model.pb") != manifest.get("original_graph_sha256")):
        raise ValueError("ILPFusion bundle must be derived from the baseline graph")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("comparison output directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root / "comparison.json", {"passed": False, "status": "incomplete"})
    results = {mode: [] for mode in ("base_compiler", "ilpfusion")}
    if embedding_xla_only:
        del results["ilpfusion"]
    elif include_post_xla or include_embedding_xla:
        results["ilpfusion_post_xla"] = []
    if include_embedding_xla or embedding_xla_only:
        results["ilpfusion_embedding_xla"] = []
        embedding_manifest = enable_embedding_auto_jit(manifest_path, root / "embedding_bundle",
                                                       model.get("embedding_xla_groups"))
    comparison_mode = "ilpfusion_embedding_xla" if embedding_xla_only else "ilpfusion"

    def execute(mode, directory, trace=False):
        directory.mkdir()
        embedding_xla = mode == "ilpfusion_embedding_xla"
        worker_mode = "ilpfusion_post_xla" if embedding_xla else mode
        args = [sys.executable, "-m", "ilpfusion.benchmark.model_worker", "--mode", worker_mode,
                "--output-dir", str(directory), "--warmup", str(warmup),
                "--iterations", str(trace_iterations if trace else iterations)]
        if mode == "base_compiler":
            args += ["--graph", str(model_dir / "model.pb"), "--feeds", str(model_dir / "feeds.npz")]
            for fetch in model["fetches"]:
                args += ["--fetch", fetch]
        else:
            args += ["--manifest", str(embedding_manifest if embedding_xla else manifest_path)]
        env = dict(os.environ)
        env["XLA_FLAGS"] = "--xla_dump_to=%s --xla_dump_hlo_as_text" % (directory / "hlo")
        if trace:
            args += ["--trace"]
            args = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                    "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                    "--output=" + str(directory / "trace")] + args
        with (directory / "process.log").open("w") as log:
            subprocess.run(args, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        verification = compare_files(model_dir / "numpy_reference.npz", directory / "outputs.npz", strict_max_abs=1e-4)
        if not verification["passed"]:
            raise RuntimeError("model differs from its independent NumPy reference")
        run = json.loads((directory / "run.json").read_text())
        run["verification"] = verification
        if trace:
            with (directory / "export.log").open("w") as log:
                subprocess.run(["nsys", "export", "--type=sqlite", "--output=" + str(directory / "trace.sqlite"),
                                str(directory / "trace.nsys-rep")], check=True, stdout=log, stderr=subprocess.STDOUT)
            run["device_metrics"] = summarize_trace(directory / "trace.sqlite", trace_iterations)
            write_manifest(directory / "device.json", run["device_metrics"])
        run["hlo_modules"] = [path.name for path in (directory / "hlo").glob("*gpu_after_optimizations.txt")]
        return run

    ratios = []
    modes = tuple(results)
    if include_embedding_xla:
        # Rotate the four modes so each occupies every position once per four rounds.
        orders = tuple(modes[index:] + modes[:index] for index in range(len(modes)))
    else:
        orders = tuple(permutations(modes))
    for index in range(rounds):
        for mode in orders[index % len(orders)]:
            results[mode].append(execute(mode, root / ("round_%d_%s" % (index, mode))))
        ratios.append(results["base_compiler"][-1]["wall_median_us"] / results[comparison_mode][-1]["wall_median_us"])
    device = {mode: execute(mode, root / ("trace_" + mode), True) for mode in results}
    summary = {}
    for mode, runs in results.items():
        medians = [run["wall_median_us"] for run in runs]
        summary[mode] = {"round_medians_us": medians, "median_wall_us": statistics.median(medians),
                         "median_wall_p90_us": statistics.median(run["wall_p90_us"] for run in runs),
                         "examples_per_second": model["batch"] * 1e6 / statistics.median(medians),
                         "gpu_kernel_sum_us": device[mode]["device_metrics"]["cost_us"],
                         "gpu_span_us": statistics.median(s["gpu_span_us"] for s in device[mode]["device_metrics"]["samples"]),
                         "kernel_counts": sorted({s["kernel_count"] for s in device[mode]["device_metrics"]["samples"]}),
                         "partition_op_counts": device[mode]["partition_op_counts"],
                         "hlo_modules": device[mode]["hlo_modules"],
                         "max_abs_error": max(value["max_abs_error"] for run in runs
                                              for value in run["verification"]["outputs"].values()),
                         "tf_xla_flags": device[mode]["tf_xla_flags"]}
    speedup = summary["base_compiler"]["median_wall_us"] / summary[comparison_mode]["median_wall_us"]
    report = {"passed": True, "status": "completed", "model": model, "rounds": rounds,
              "iterations_per_round": iterations, "warmup": warmup, "trace_iterations": trace_iterations,
              "timing": "unprofiled Session.run + output DtoH + device sync; resident inputs; compilation/upload excluded",
              "paired_round_speedups": ratios, "compared_ilpfusion_mode": comparison_mode,
              "wall_latency_change_percent": (1 / speedup - 1) * 100,
              "summary": summary, "environment": {key: device["base_compiler"][key] for key in ("tf_version", "tf_build", "gpu", "driver")},
              "predicted_ilpfusion_gpu_us": manifest["predicted_cost_us"],
              "scope": "base compiler uses TensorFlow Grappler and XLA auto-JIT; execution boundaries differ by mode"}
    if embedding_xla_only:
        report["wall_speedup_base_over_embedding_xla"] = speedup
    else:
        measured_gpu = summary["ilpfusion"]["gpu_kernel_sum_us"]
        report["wall_speedup_base_over_ilpfusion"] = speedup
        report["prediction_error_percent"] = (manifest["predicted_cost_us"] / measured_gpu - 1) * 100
    if "ilpfusion_post_xla" in summary:
        post = summary["ilpfusion_post_xla"]["median_wall_us"]
        report.update(
            wall_speedup_ilpfusion_over_post_xla=summary["ilpfusion"]["median_wall_us"] / post,
            wall_speedup_base_over_post_xla=summary["base_compiler"]["median_wall_us"] / post,
            paired_ilpfusion_over_post_xla=[strict["wall_median_us"] / hybrid["wall_median_us"]
                                            for strict, hybrid in zip(results["ilpfusion"], results["ilpfusion_post_xla"])],
        )
    if include_embedding_xla and not embedding_xla_only:
        embedding = summary["ilpfusion_embedding_xla"]["median_wall_us"]
        report.update(
            wall_speedup_ilpfusion_over_embedding_xla=summary["ilpfusion"]["median_wall_us"] / embedding,
            wall_speedup_post_xla_over_embedding_xla=summary["ilpfusion_post_xla"]["median_wall_us"] / embedding,
            paired_post_xla_over_embedding_xla=[post["wall_median_us"] / gathered["wall_median_us"]
                                                for post, gathered in zip(results["ilpfusion_post_xla"],
                                                                          results["ilpfusion_embedding_xla"])],
        )
    write_manifest(root / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--post-xla", action="store_true", help="also apply Grappler and auto-JIT to the ILPFusion graph")
    parser.add_argument("--embedding-xla", action="store_true", help="also make embedding lookup and combine regions eligible for auto-JIT")
    parser.add_argument("--embedding-xla-only", action="store_true", help="compare only base and targeted ILPFusion + XLA")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--trace-iterations", type=int, default=30)
    args = parser.parse_args()
    report = compare(args.model_dir, args.manifest, args.output_dir, args.rounds, args.iterations,
                     trace_iterations=args.trace_iterations, include_post_xla=args.post_xla,
                     include_embedding_xla=args.embedding_xla, embedding_xla_only=args.embedding_xla_only)
    print(json.dumps({mode: stats["median_wall_us"] for mode, stats in report["summary"].items()}, indent=2))


if __name__ == "__main__":
    main()
