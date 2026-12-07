"""Paired, fresh-process base-compiler/ILPFusion wall and GPU comparison."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

from ilpfusion.benchmark.artifact import read_manifest, sha256, write_manifest
from ilpfusion.benchmark.verify_equivalence import compare_files
from ilpfusion.profiler.trace import summarize_trace


def compare(model_dir, manifest_path, output_dir, rounds=4, iterations=300, warmup=30, trace_iterations=30):
    if rounds < 2 or iterations < 3 or trace_iterations < 3:
        raise ValueError("at least two rounds and three samples required")
    model_dir, root = Path(model_dir).resolve(), Path(output_dir).resolve()
    manifest_path = Path(manifest_path).resolve()
    model = json.loads((model_dir / "model.json").read_text())
    manifest = read_manifest(manifest_path)
    if sha256(model_dir / "feeds.npz") != manifest["feeds"]["sha256"]:
        raise ValueError("comparison inputs differ")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("comparison output directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root / "comparison.json", {"passed": False, "status": "incomplete"})
    results = {mode: [] for mode in ("base_compiler", "ilpfusion")}

    def execute(mode, directory, trace=False):
        directory.mkdir()
        args = [sys.executable, "-m", "ilpfusion.benchmark.model_worker", "--mode", mode,
                "--output-dir", str(directory), "--warmup", str(warmup),
                "--iterations", str(trace_iterations if trace else iterations)]
        if mode == "base_compiler":
            args += ["--graph", str(model_dir / "model.pb"), "--feeds", str(model_dir / "feeds.npz")]
            for fetch in model["fetches"]:
                args += ["--fetch", fetch]
        else:
            args += ["--manifest", str(manifest_path)]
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
            raise RuntimeError("model differs from independent NumPy DLRM reference")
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
    for index in range(rounds):
        order = ["base_compiler", "ilpfusion"] if index % 2 == 0 else ["ilpfusion", "base_compiler"]
        for mode in order:
            results[mode].append(execute(mode, root / ("round_%d_%s" % (index, mode))))
        ratios.append(results["base_compiler"][-1]["wall_median_us"] / results["ilpfusion"][-1]["wall_median_us"])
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
    speedup = summary["base_compiler"]["median_wall_us"] / summary["ilpfusion"]["median_wall_us"]
    measured_gpu = summary["ilpfusion"]["gpu_kernel_sum_us"]
    report = {"passed": True, "status": "completed", "model": model, "rounds": rounds,
              "iterations_per_round": iterations, "warmup": warmup, "trace_iterations": trace_iterations,
              "timing": "unprofiled Session.run + output DtoH + device sync; resident inputs; compilation/upload excluded",
              "paired_round_speedups": ratios, "wall_speedup_base_over_ilpfusion": speedup,
              "wall_latency_change_percent": (1 / speedup - 1) * 100,
              "summary": summary, "environment": {key: device["base_compiler"][key] for key in ("tf_version", "tf_build", "gpu", "driver")},
              "predicted_ilpfusion_gpu_us": manifest["predicted_cost_us"],
              "prediction_error_percent": (manifest["predicted_cost_us"] / measured_gpu - 1) * 100,
              "scope": "untrained small DLRM; base compiler is upstream TF Grappler+auto-JIT; pipelines also differ in compilation boundaries"}
    write_manifest(root / "comparison.json", report)
    return report
