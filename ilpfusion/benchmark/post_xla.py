"""Allow auto-JIT on selected materialized embedding lookup and combine units."""

import re
import shutil

from ilpfusion.benchmark.artifact import read_manifest, sha256, write_manifest


def enable_embedding_auto_jit(manifest_path, output_dir, groups=None):
    from tensorflow.core.framework import graph_pb2

    manifest = read_manifest(manifest_path)
    parent_graph = manifest["graph"]
    definition = graph_pb2.GraphDef.FromString((manifest_path.parent / parent_graph["path"]).read_bytes())
    by_source = {unit["covers"][0]: unit for unit in manifest["units"] if len(unit["covers"]) == 1}
    if groups is None:
        groups = [{"concat": "interaction/fields", "gathers": [name for name in by_source
                                                             if re.fullmatch(r"embedding_\d+/lookup", name)]}]
    if not groups:
        raise ValueError("expected at least one embedding auto-JIT group")
    selected = {}
    for group in groups:
        if "concat" in group:
            combine = [group["concat"]]
            expected_ops = ["ConcatV2"]
        else:
            combine = [group["pack"], group["sum"]]
            expected_ops = ["Pack", "Sum"]
        reducers = [by_source.get(name) for name in combine]
        gather_names = group["gathers"]
        gathers = [by_source.get(name) for name in gather_names]
        if (len(set(gather_names)) < 2 or any(unit is None or unit["op"] != "GatherV2" for unit in gathers)
                or any(unit is None or unit["op"] != op for unit, op in zip(reducers, expected_ops))):
            raise ValueError("missing embedding lookup or combine units for " + combine[0])
        inputs = reducers[0]["live_in"][:-1] if expected_ops[0] == "ConcatV2" else reducers[0]["live_in"]
        if (not {tensor for unit in gathers for tensor in unit["live_out"]} <= set(inputs)
                or (len(reducers) == 2 and reducers[1]["live_in"][:1] != reducers[0]["live_out"])):
            raise ValueError("unexpected embedding lookup or combine dependencies for " + combine[0])
        selected.update((unit["execution_node"], unit) for unit in [*gathers, *reducers])

    nodes = {node.name: node for node in definition.node}
    for name, unit in selected.items():
        node = nodes[name]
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
                                      "eligible_nodes": list(selected)}
    output_path = output_dir / "manifest.json"
    write_manifest(output_path, manifest)
    return output_path
