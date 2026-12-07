"""Sample one candidate boundary at a time; sampling is never timed as GPU cost."""

import hashlib
from pathlib import Path
import shutil

from ilpfusion.benchmark.artifact import RUNTIME, sha256, write_manifest
from ilpfusion.benchmark.runtime import configure_tensorflow, session_config
from ilpfusion.graph.analysis import digest_json


def prepare_samples(pool, identifiers, output_dir):
    tf = configure_tensorflow()
    import numpy as np
    from tensorflow.core.framework import graph_pb2

    definition = graph_pb2.GraphDef.FromString(pool.checked_path(pool.data["normalized"]).read_bytes())
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(definition, name="")
    with np.load(pool.checked_path(pool.data["feeds"]), allow_pickle=False) as archive:
        feeds = dict(archive)
    if feeds.keys() != pool.analysis["feeds"].keys():
        raise ValueError("sample feeds mismatch")
    for name, value in feeds.items():
        expected = pool.analysis["feeds"][name]
        if (list(value.shape) != expected["shape"] or str(value.dtype) != expected["dtype"]
                or not np.isfinite(value).all()):
            raise ValueError("sample feed shape/dtype/value mismatch")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    signatures = {}
    with tf.compat.v1.Session(graph=graph, config=session_config(tf)) as session:
        for identifier in identifiers:
            record = pool.records[identifier]
            names = list(dict.fromkeys(record["live_in"] + record["live_out"]))
            values = session.run({name: name for name in names}, feed_dict=feeds)
            directory = output_dir / identifier
            directory.mkdir()
            shutil.copyfile(pool.checked_path(record["graph"]), directory / "candidate.pb")
            arrays = {target: values[name] for name, target in record["artifact_inputs"].items()}
            np.savez(directory / "feeds.npz", **arrays)
            np.savez(directory / "reference.npz", **{name: values[name] for name in record["live_out"]})
            signature = digest_json({name: {"shape": list(value.shape), "dtype": str(value.dtype),
                                           "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest()}
                                     for name, value in arrays.items()})
            signatures[identifier] = signature
            artifact = graph_pb2.GraphDef.FromString((directory / "candidate.pb").read_bytes())
            execution = next(node for node in artifact.node if node.name == record["execution_nodes"][0])
            manifest = {"artifact_schema_version": 1, "coverage_mode": "partition", "runtime": RUNTIME,
                        "graph": {"path": "candidate.pb", "sha256": sha256(directory / "candidate.pb")},
                        "feeds": {"path": "feeds.npz", "sha256": sha256(directory / "feeds.npz")},
                        "inputs": {name: {"shape": list(value.shape), "dtype": str(value.dtype)} for name, value in arrays.items()},
                        "outputs": record["artifact_outputs"], "operators": record["covers"],
                        "allow_empty_gpu": record["backend"] == "tf_view",
                        "input_devices": {target: next(n.device for n in artifact.node if n.name == target.rsplit(":", 1)[0])
                                          for target in record["artifact_inputs"].values()},
                        "units": [{"id": identifier, "kind": record["kind"], "covers": record["covers"],
                                   "execution_node": execution.name, "op": execution.op,
                                   "live_in": list(execution.input),
                                   "live_out": [record["artifact_outputs"][name] for name in record["live_out"]]}]}
            write_manifest(directory / "manifest.json", manifest)
    return signatures
