"""Allow auto-JIT on the materialized DLRM embedding lookup and concat units."""

import re
import shutil

from ilpfusion.benchmark.artifact import read_manifest, sha256, write_manifest


def enable_embedding_auto_jit(manifest_path, output_dir):
    from tensorflow.core.framework import graph_pb2

    manifest = read_manifest(manifest_path)
    parent_graph = manifest["graph"]
    definition = graph_pb2.GraphDef.FromString((manifest_path.parent / parent_graph["path"]).read_bytes())
    units = manifest["units"]
    fields = next((unit for unit in units if unit["covers"] == ["interaction/fields"]), None)
    gathers = [unit for unit in units if unit["op"] == "GatherV2" and len(unit["covers"]) == 1
               and re.fullmatch(r"embedding_\d+/lookup", unit["covers"][0])]
    if (fields is None or fields["op"] != "ConcatV2" or len(gathers) < 2
            or not {tensor for unit in gathers for tensor in unit["live_out"]} <= set(fields["live_in"][:-1])):
        raise ValueError("expected DLRM embedding lookup units feeding interaction/fields ConcatV2")

    nodes = {node.name: node for node in definition.node}
    for unit in [*gathers, fields]:
        node = nodes[unit["execution_node"]]
        if node.op != unit["op"] or "_XlaCompile" not in node.attr or node.attr["_XlaCompile"].b:
            raise ValueError("expected a materialized unit marked ineligible for XLA auto-JIT")
        del node.attr["_XlaCompile"]

    output_dir.mkdir()
    graph_path = output_dir / "embedding_auto_jit.pb"
    graph_path.write_bytes(definition.SerializeToString(deterministic=True))
    feed_path = output_dir / "feeds.npz"
    shutil.copyfile(manifest_path.parent / manifest["feeds"]["path"], feed_path)
    manifest["graph"] = {"path": graph_path.name, "sha256": sha256(graph_path)}
    manifest["feeds"]["path"] = feed_path.name
    manifest["embedding_auto_jit"] = {"parent_graph_sha256": parent_graph["sha256"],
                                      "eligible_nodes": [unit["execution_node"] for unit in [*gathers, fields]]}
    output_path = output_dir / "manifest.json"
    write_manifest(output_path, manifest)
    return output_path
