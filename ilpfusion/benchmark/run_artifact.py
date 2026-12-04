"""Reload a bundle in a fresh process; collect outputs and partition evidence.

Wall latency is reported as wall latency only. This is not a device profiler.
"""

import argparse
import json
from pathlib import Path
import statistics
import time

from .artifact import read_manifest
from .runtime import configure_tensorflow, session_config


def run(manifest_path, output_dir, warmup=3, iterations=5):
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations positive")
    manifest_path = Path(manifest_path)
    manifest = read_manifest(manifest_path)
    tf = configure_tensorflow()
    import numpy as np
    from google.protobuf import text_format
    from tensorflow.core.framework import graph_pb2

    graph_def = graph_pb2.GraphDef.FromString(
        (manifest_path.parent / manifest["graph"]["path"]).read_bytes())
    nodes = {node.name: node for node in graph_def.node}
    functions = {function.signature.name: function for function in graph_def.library.function}
    for unit in manifest["units"]:
        actual = nodes.get(unit["execution_node"])
        if actual is None or actual.op != unit["op"] or list(actual.input) != unit["live_in"]:
            raise ValueError("exported unit ABI mismatch: " + unit["id"])
        if unit["kind"] == "instruction":
            function = functions.get(actual.op)
            if (function is None or not function.attr["_XlaMustCompile"].b
                    or not function.attr["_noinline"].b or not actual.attr["_XlaMustCompile"].b):
                raise ValueError("missing explicit XLA function: " + unit["id"])
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(graph_def, name="")
    for unit in manifest["units"]:
        for tensor_name in unit["live_out"]:
            graph.get_tensor_by_name(tensor_name)
    with np.load(manifest_path.parent / manifest["feeds"]["path"], allow_pickle=False) as archive:
        if set(archive.files) != set(manifest["inputs"]):
            raise ValueError("feed names differ from the manifest")
        feeds = {name: archive[name] for name in archive.files}
    for name, spec in manifest["inputs"].items():
        value = feeds[name]
        tensor = graph.get_tensor_by_name(name)
        if (list(value.shape) != spec["shape"] or str(value.dtype) != spec["dtype"]
                or tensor.shape.as_list() != spec["shape"]
                or tensor.dtype.name != spec["dtype"]):
            raise ValueError("feed shape/dtype specialization mismatch: " + name)
        if not np.isfinite(value).all():
            raise ValueError("nonfinite feed: " + name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fetches = {name: graph.get_tensor_by_name(actual)
               for name, actual in manifest["outputs"].items()}
    samples = []
    metadata = tf.compat.v1.RunMetadata()
    with tf.compat.v1.Session(graph=graph, config=session_config(tf)) as session:
        for _ in range(warmup):
            session.run(fetches, feed_dict=feeds)
        # Partition collection is untimed and includes all compiled call sites.
        outputs = session.run(fetches, feed_dict=feeds, run_metadata=metadata,
                              options=tf.compat.v1.RunOptions(output_partition_graphs=True))
        for _ in range(iterations):
            start = time.perf_counter_ns()
            session.run(fetches, feed_dict=feeds)
            samples.append((time.perf_counter_ns() - start) / 1000)
    partitions = []
    for i, partition in enumerate(metadata.partition_graphs):
        filename = "partition_%d.pbtxt" % i
        (output_dir / filename).write_text(text_format.MessageToString(partition), encoding="utf-8")
        partitions.append(filename)
    if not partitions:
        raise RuntimeError("TensorFlow did not return partition graphs")
    partition_nodes = {n.name: n for p in metadata.partition_graphs for n in p.node}
    boundary_checks = []
    for unit in manifest["units"]:
        actual = partition_nodes.get(unit["execution_node"])
        if actual is None or actual.op != unit["op"] or "GPU:0" not in actual.device:
            raise RuntimeError("execution boundary/device changed: " + unit["id"])
        if unit["kind"] == "instruction":
            if not actual.attr["_XlaMustCompile"].b:
                raise RuntimeError("XLA compilation intent lost: " + unit["id"])
        boundary_checks.append(unit["id"])
    np.savez(output_dir / "outputs.npz", **outputs)
    report = {"tf_version": tf.__version__, "build": tf.sysconfig.get_build_info(),
              "gpu": [tf.config.experimental.get_device_details(d)
                      for d in tf.config.list_physical_devices("GPU")],
              "runtime": manifest["runtime"], "graph_sha256": manifest["graph"]["sha256"],
              "wall_samples_us": samples, "wall_median_us": statistics.median(samples),
              "gpu_time_us": None, "warmup": warmup, "iterations": iterations,
              "partition_graphs": partitions, "verified_boundaries": boundary_checks}
    (output_dir / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.output_dir, args.warmup, args.iterations), indent=2))


if __name__ == "__main__":
    main()
