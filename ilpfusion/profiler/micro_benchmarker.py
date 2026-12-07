"""Profile individual M/N/K artifacts with Nsight, cache and export real costs."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

from ilpfusion.benchmark.artifact import sha256, write_manifest
from ilpfusion.candidates.pool import CandidatePool
from ilpfusion.graph.analysis import digest_json
from .config import ProfileConfig
from .cost_cache import CostCache
from .evidence import read_measurement
from .shape_tracer import prepare_samples
from .trace import METRIC, summarize_trace


def profile_pool(pool_path, validation_path, output_dir, config=None, cache_path=None, candidate_ids=None, nsys="nsys"):
    config = config or ProfileConfig()
    config.validate()
    pool = CandidatePool(pool_path)
    eligible = pool.eligible_ids(validation_path)
    requested = set(eligible) if candidate_ids is None else set(candidate_ids)
    if not requested or not requested <= eligible or (candidate_ids is not None and len(requested) != len(candidate_ids)):
        raise ValueError("profiling IDs must be unique, available candidates")
    identifiers = [identifier for identifier in pool.records if identifier in requested]
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("profiling output directory must be empty")
    executable = shutil.which(nsys)
    if executable is None:
        raise RuntimeError("Nsight Systems is required; no wall-time fallback")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(output_dir / "costs.json", {"status": "incomplete", "cost_source": "nsys_gpu"})
    write_manifest(output_dir / "config.json", config.to_dict())
    # Clear inherited auto-JIT. Keep this exact environment for context capture
    # and every nsys child. The worker also checks software/device identity.
    env = dict(os.environ)
    env["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
    with (output_dir / "environment.log").open("w") as log:
        subprocess.run([sys.executable, "-m", "ilpfusion.profiler.worker", "--config", str(output_dir / "config.json"),
                        "--environment-output", str(output_dir / "environment.json")],
                       check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    environment = json.loads((output_dir / "environment.json").read_text())
    context = {"environment": environment, "config": config.to_dict(), "metric": METRIC,
               "nsys_version": subprocess.check_output([executable, "--version"], text=True).strip(),
               "implementation": {name: sha256(Path(__file__).parent / name)
                                  for name in ("worker.py", "trace.py", "shape_tracer.py", "config.py",
                                               "micro_benchmarker.py", "evidence.py")}}
    signatures = prepare_samples(pool, identifiers, output_dir / "samples")
    cache = CostCache(cache_path) if cache_path else None
    result_dir = output_dir / "measurements"
    result_dir.mkdir()
    costs, measurements, failures, cache_hits = {}, {}, {}, []
    for identifier in identifiers:
        key_context = {"profile_context": context, "pool_sha256": pool.sha256,
                       "validation_sha256": sha256(validation_path), "id": identifier,
                       "graph_sha256": pool.records[identifier]["graph"]["sha256"],
                       "inputs_value_sha256": signatures[identifier]}
        key = digest_json(key_context)
        directory = result_dir / identifier
        cached = cache.get(key) if cache else None
        if cached:
            shutil.copytree(cached, directory)
            cache_hits.append(identifier)
        else:
            shutil.copytree(output_dir / "samples" / identifier, directory)
        try:
            if not cached:
                with (directory / "nsys.log").open("w") as log:
                    subprocess.run([executable, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                                    "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                                    "--output=" + str(directory / "trace"), sys.executable,
                                    "-m", "ilpfusion.profiler.worker", "--config", str(output_dir / "config.json"),
                                    "--expected-environment", str(output_dir / "environment.json"), "--directory", str(directory)],
                                   check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
                with (directory / "export.log").open("w") as log:
                    subprocess.run([executable, "export", "--type=sqlite", "--output=" + str(directory / "trace.sqlite"),
                                    str(directory / "trace.nsys-rep")], check=True, stdout=log, stderr=subprocess.STDOUT)
                measurement = {"measurement_schema_version": 1, "id": identifier, "passed": True,
                               "cache_key": key, "cache_context": key_context,
                               "allow_empty_gpu": pool.records[identifier]["backend"] == "tf_view",
                               **summarize_trace(directory / "trace.sqlite", config.iterations,
                                                 pool.records[identifier]["backend"] == "tf_view")}
                for field, filename in (("trace", "trace.sqlite"), ("raw_trace", "trace.nsys-rep"),
                                         ("worker", "worker.json"), ("manifest", "manifest.json"),
                                         ("graph", "candidate.pb"), ("feeds", "feeds.npz"), ("reference", "reference.npz")):
                    measurement[field] = {"path": filename, "sha256": sha256(directory / filename)}
                write_manifest(directory / "result.json", measurement)
            measurement = read_measurement(directory)
            if cache and not cached:
                cache.put(directory)
            costs[identifier] = measurement["cost_us"]
            measurements[identifier] = {"path": str((directory / "result.json").relative_to(output_dir)),
                                        "sha256": sha256(directory / "result.json")}
        except (subprocess.CalledProcessError, ValueError, OSError, RuntimeError, sqlite3.Error, KeyError) as exc:
            failures[identifier] = str(exc)
    originals = {identifier for identifier, record in pool.records.items() if record["kind"] == "original"}
    report = {"cost_schema_version": 1, "cost_source": "nsys_gpu", "status": "completed", "metric": METRIC,
              "pool_sha256": pool.sha256, "validation_sha256": sha256(validation_path),
              "pool_context_sha256": pool.data["context_sha256"], "profile_context": context,
              "profile_context_sha256": digest_json(context), "costs_us": costs, "measurements": measurements,
              "failures": failures, "requested_ids": identifiers, "cache_hits": cache_hits,
              "usable_for_partition": originals <= costs.keys()}
    write_manifest(output_dir / "costs.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache")
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--gpu-warmup", type=int, default=10)
    parser.add_argument("--cache-policy", choices=("hot", "flush_l2"), default="hot")
    parser.add_argument("--flush-bytes", type=int, default=0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--candidate", action="append")
    group.add_argument("--op-name", help="profile the unique original M for this graph node")
    args = parser.parse_args()
    selected = args.candidate
    if args.op_name:
        pool = CandidatePool(args.pool)
        selected = [identifier for identifier, record in pool.records.items()
                    if record["kind"] == "original" and record["covers"] == [args.op_name]]
        if len(selected) != 1:
            raise ValueError("op-name must identify exactly one original operator")
    config = ProfileConfig(args.iterations, args.warmup, args.gpu_warmup, args.cache_policy, args.flush_bytes)
    report = profile_pool(args.pool, args.validation, args.output_dir, config, args.cache, selected, args.nsys)
    print(json.dumps({"cost_source": report["cost_source"], "metric": report["metric"],
                      "costs_us": report["costs_us"], "failures": report["failures"],
                      "usable_for_partition": report["usable_for_partition"], "cache_hits": len(report["cache_hits"])}, indent=2))
    if (selected is None and not report["usable_for_partition"]) or (selected is not None and report["failures"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
