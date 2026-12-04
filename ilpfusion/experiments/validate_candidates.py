"""Validate discovered artifacts on GPU, each in a separate interpreter.

This correctness probe fetches intermediate values, not performance data. It is
intended for small graphs. It does not assign costs or enable solver selection.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ilpfusion.benchmark.artifact import RUNTIME, sha256, write_manifest
from ilpfusion.benchmark.runtime import configure_tensorflow, session_config
from ilpfusion.benchmark.verify_equivalence import compare_outputs, compare_files
from ilpfusion.graph.tensors import tensor_name


def validate_pool(pool_path, output_dir, candidate_ids=None):
    pool_path = Path(pool_path).resolve()
    root = pool_path.parent
    pool = json.loads(pool_path.read_text())
    if pool.get("candidate_pool_schema_version") != 1 or pool.get("status") != "discovered_unweighted":
        raise ValueError("expected an unweighted candidate pool v1")

    def checked_path(entry):
        path = (root / entry["path"]).resolve()
        if root not in path.parents or sha256(path) != entry["sha256"]:
            raise ValueError("pool artifact path/digest mismatch")
        return path

    normalized_path = checked_path(pool["normalized"])
    source_path = checked_path(pool["source"])
    feeds_path = checked_path(pool["feeds"])
    analysis = json.loads(checked_path(pool["analysis"]).read_text())
    ids = {record["id"] for record in pool["candidates"]}
    if candidate_ids is not None and (len(set(candidate_ids)) != len(candidate_ids) or not set(candidate_ids) <= ids):
        raise ValueError("unknown or duplicate candidate IDs")
    selected = [record for record in pool["candidates"] if candidate_ids is None or record["id"] in candidate_ids]
    if not selected:
        raise ValueError("no candidates requested")
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("validation output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(output_dir / "validation.json", {"passed": False, "status": "incomplete"})
    tf = configure_tensorflow()
    import numpy as np
    from tensorflow.core.framework import graph_pb2

    with np.load(feeds_path, allow_pickle=False) as archive:
        feeds = dict(archive)

    def execute(path, fetches):
        definition = graph_pb2.GraphDef.FromString(path.read_bytes())
        by_name = {node.name: node for node in definition.node}
        needed, pending = set(), [tensor_name(value).node for value in fetches.values()]
        while pending:
            name = pending.pop()
            if name not in needed:
                needed.add(name)
                pending.extend(tensor_name(value).node for value in by_name[name].input)
        needed.update(tensor_name(value).node for value in feeds)
        kept = [node for node in definition.node if node.name in needed]
        del definition.node[:]
        definition.node.extend(kept)
        definition.library.Clear()
        for node in definition.node:
            node.device = "/device:GPU:0"
        graph = tf.Graph()
        with graph.as_default():
            tf.import_graph_def(definition, name="")
        with tf.compat.v1.Session(graph=graph, config=session_config(tf)) as session:
            return session.run(fetches, feed_dict=feeds)

    original = execute(source_path, {name: name for name in analysis["fetch_map"]})
    values = execute(normalized_path, {info["name"]: info["name"] for info in analysis["tensors"]})
    normalized = {name: values[target] for name, target in analysis["fetch_map"].items()}
    normalization = compare_outputs(original, normalized, strict_max_abs=1e-4)
    report = {"passed": normalization["passed"], "status": "completed",
              "pool_sha256": sha256(pool_path), "tf_version": tf.__version__,
              "normalization": normalization, "candidates": [],
              "scope": "correctness only; no costs and no solver availability"}
    for record in selected:
        directory = output_dir / record["id"]
        directory.mkdir()
        try:
            descriptor = checked_path({"path": record["artifact"], "sha256": record["artifact_sha256"]})
            saved = json.loads(descriptor.read_text())
            if saved != {key: value for key, value in record.items() if key != "artifact_sha256"}:
                raise ValueError("candidate descriptor does not match the pool")
            artifact_path = checked_path(record["graph"])
            shutil.copyfile(artifact_path, directory / "candidate.pb")
            candidate_feeds = {target: values[name] for name, target in record["artifact_inputs"].items()}
            np.savez(directory / "feeds.npz", **candidate_feeds)
            np.savez(directory / "reference.npz", **{name: values[name] for name in record["live_out"]})
            definition = graph_pb2.GraphDef.FromString(artifact_path.read_bytes())
            execution_node = record["execution_nodes"][0]
            execution_op = next(node.op for node in definition.node if node.name == execution_node)
            manifest = {"artifact_schema_version": 1, "coverage_mode": "partition", "runtime": RUNTIME,
                        "graph": {"path": "candidate.pb", "sha256": sha256(directory / "candidate.pb")},
                        "feeds": {"path": "feeds.npz", "sha256": sha256(directory / "feeds.npz")},
                        "inputs": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                   for name, value in candidate_feeds.items()},
                        "outputs": record["artifact_outputs"], "operators": record["covers"],
                        "units": [{"id": record["id"], "kind": record["kind"], "covers": record["covers"],
                                   "execution_node": execution_node, "op": execution_op,
                                   "live_in": [record["artifact_inputs"][name] for name in record["live_in"]],
                                   "live_out": [record["artifact_outputs"][name] for name in record["live_out"]]}]}
            write_manifest(directory / "manifest.json", manifest)
            env = dict(os.environ)
            env["XLA_FLAGS"] = "--xla_dump_to=%s --xla_dump_hlo_as_text" % (directory / "hlo")
            with (directory / "process.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "ilpfusion.benchmark.run_artifact",
                                "--manifest", str(directory / "manifest.json"),
                                "--output-dir", str(directory / "run"), "--warmup", "1", "--iterations", "1"],
                               check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            comparison = compare_files(directory / "reference.npz", directory / "run" / "outputs.npz",
                                       strict_max_abs=1e-4)
            modules = sorted(path.name for path in (directory / "hlo").glob("*gpu_after_optimizations.txt"))
            if record["kind"] == "instruction" and not modules:
                raise RuntimeError("missing optimized GPU HLO dump")
            result = {"id": record["id"], "kind": record["kind"], "covers": record["covers"],
                      "passed": comparison["passed"], "comparison": comparison,
                      "hlo_modules": modules, "selectable": False, "cost_us": None}
        except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            result = {"id": record["id"], "passed": False, "error": str(exc),
                      "selectable": False, "cost_us": None}
        report["candidates"].append(result)
        report["passed"] = report["passed"] and result["passed"]
    write_manifest(output_dir / "validation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate", action="append")
    args = parser.parse_args()
    report = validate_pool(args.pool, args.output_dir, args.candidate)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
