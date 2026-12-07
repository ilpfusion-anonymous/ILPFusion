"""Export unweighted candidates and isolated execution artifacts from a frozen graph.

Paths in pool.json and artifact descriptors are relative to the pool directory.
This is a candidate-pool schema, not a weighted planner Problem. Every discovered
candidate remains unvalidated and unselectable until backend validation/profiling.
"""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil

from ilpfusion.benchmark.artifact import RUNTIME, sha256, write_manifest
from ilpfusion.graph.analysis import GraphAnalysis
from .generate import EnumerationConfig, generate_candidates


def export_pool(graph_path, feeds_path, fetches, output_dir, config=None):
    os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
    import numpy as np
    import tensorflow as tf
    from tensorflow.core.framework import graph_pb2
    from ilpfusion.backends.candidate_graph import build_candidate_graph

    if not tf.__version__.startswith("2.12."):
        raise RuntimeError("candidate export requires TensorFlow 2.12.x")
    config = config or EnumerationConfig()
    config.validate()
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("candidate output directory must be empty")
    source_bytes = Path(graph_path).read_bytes()
    source = graph_pb2.GraphDef.FromString(source_bytes)
    with np.load(feeds_path, allow_pickle=False) as archive:
        specs = {}
        for name in archive.files:
            array = archive[name]
            if str(array.dtype) not in {"float32", "int32", "int64"} or not np.isfinite(array).all():
                raise ValueError("feeds must contain finite float32/int32/int64 arrays: " + name)
            specs[name] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    analysis = GraphAnalysis(source, specs, fetches)
    candidates = generate_candidates(analysis, config)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts").mkdir()
    (output_dir / "source.pb").write_bytes(source_bytes)
    normalized = analysis.graph_def()
    (output_dir / "normalized.pb").write_bytes(normalized.SerializeToString(deterministic=True))
    shutil.copyfile(feeds_path, output_dir / "feeds.npz")
    write_manifest(output_dir / "analysis.json", analysis.to_dict())
    records = []
    for candidate in candidates:
        artifact = build_candidate_graph(analysis, candidate)
        stem = "artifacts/" + candidate.id
        graph_file = stem + ".pb"
        (output_dir / graph_file).write_bytes(artifact.graph_def.SerializeToString(deterministic=True))
        record = {**candidate.to_dict(), "artifact": stem + ".json",
                  "graph": {"path": graph_file, "sha256": sha256(output_dir / graph_file)},
                  "context_sha256": analysis.context_sha256, "runtime": RUNTIME,
                  "constant_binding": "boundary_arguments",
                  "artifact_inputs": artifact.inputs, "artifact_outputs": artifact.outputs,
                  "execution_nodes": artifact.execution_nodes}
        write_manifest(output_dir / record["artifact"], record)
        records.append({**record, "artifact_sha256": sha256(output_dir / record["artifact"])})
    pool = {"candidate_pool_schema_version": 1, "status": "discovered_unweighted",
            "operators": list(analysis.operators), "candidates": records,
            "context_sha256": analysis.context_sha256,
            "source": {"path": "source.pb", "sha256": sha256(output_dir / "source.pb")},
            "normalized": {"path": "normalized.pb", "sha256": analysis.normalized_sha256},
            "feeds": {"path": "feeds.npz", "sha256": sha256(output_dir / "feeds.npz")},
            "analysis": {"path": "analysis.json", "sha256": sha256(output_dir / "analysis.json")},
            "enumeration": asdict(config), "tf_version": tf.__version__,
            "build": tf.sysconfig.get_build_info()}
    write_manifest(output_dir / "pool.json", pool)
    return pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True)
    parser.add_argument("--feeds", required=True)
    parser.add_argument("--fetch", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-nodes", type=int, default=8)
    parser.add_argument("--max-per-seed", type=int, default=8)
    args = parser.parse_args()
    pool = export_pool(args.graph, args.feeds, args.fetch, args.output_dir,
                       EnumerationConfig(max_nodes=args.max_nodes, max_per_seed=args.max_per_seed))
    print(json.dumps({"status": pool["status"], "operators": len(pool["operators"]),
                      "counts": {kind: sum(c["kind"] == kind for c in pool["candidates"])
                                 for kind in ("original", "pattern", "instruction")}}, indent=2))


if __name__ == "__main__":
    main()
