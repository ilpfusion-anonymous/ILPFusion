"""Compose the exact profiled/validated unit artifacts into a Frozen GraphDef.

Inputs and outputs are rewired by full tensor port. The final FunctionDef library
is self-contained. Export always verifies numerical equivalence in new Python
processes; no process-local function registration can mask a missing definition.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from ilpfusion.benchmark.artifact import RUNTIME, sha256, write_manifest
from ilpfusion.benchmark.runtime import configure_tensorflow
from ilpfusion.benchmark.verify_equivalence import compare_files
from ilpfusion.build_partition import dependencies
from ilpfusion.candidates.pool import CandidatePool
from ilpfusion.graph.analysis import GraphAnalysis
from ilpfusion.graph.tensors import tensor_name
from ilpfusion.partition import PartitionProblem


def compose(pool, problem, solution, validation_path, cost_path=None):
    """Return graph/manifest data without writing or executing the source graph."""
    import tensorflow as tf
    from tensorflow.core.framework import graph_pb2

    problem.check_solution(solution)
    if (problem.pool_sha256 != pool.sha256 or problem.context_sha256 != pool.data["context_sha256"]
            or problem.validation_sha256 != sha256(validation_path)
            or problem.dependencies != dependencies(pool.analysis)):
        raise ValueError("problem/pool/validation provenance mismatch")
    eligible = pool.eligible_ids(validation_path)
    if problem.cost_source == "nsys_gpu":
        if cost_path is None:
            raise ValueError("real GPU plans require the original profiling cost evidence")
        from ilpfusion.profiler.evidence import measured_weights
        weights, evidence = measured_weights(cost_path, pool, validation_path)
        if (evidence != problem.profile_evidence or set(weights) != {candidate.id for candidate in problem.candidates}
                or any(weights[candidate.id] != candidate.cost_us for candidate in problem.candidates)):
            raise ValueError("problem GPU weights do not match profiling evidence")
    for candidate in problem.candidates:
        record = pool.records.get(candidate.id)
        if (candidate.id not in eligible or record is None or tuple(record["covers"]) != candidate.covers
                or any(getattr(candidate, field) != record[field] for field in ("kind", "backend", "ir", "artifact"))):
            raise ValueError("problem candidate does not match validated pool")
    source = graph_pb2.GraphDef.FromString(pool.checked_path(pool.data["source"]).read_bytes())
    analysis = GraphAnalysis(source, pool.analysis["feeds"], tuple(pool.analysis["fetch_map"]))
    if analysis.to_dict() != pool.analysis or tuple(pool.data["operators"]) != problem.operators:
        raise ValueError("pool analysis does not match source semantics")
    normalized = analysis.graph_def()
    records = [pool.records[identifier] for identifier in solution["selected_ids"]]
    owners = {name: record["id"] for record in records for name in record["covers"]}
    order = analysis.quotient_order(owners)
    if order is None:
        raise ValueError("selected units have a quotient cycle")
    by_id = {record["id"]: record for record in records}
    graph = graph_pb2.GraphDef()
    graph.versions.CopyFrom(normalized.versions)
    providers = {}
    for node in normalized.node:
        if node.op in {"Placeholder", "Const"}:
            graph.node.append(node)
            providers[node.name + ":0"] = node.name + ":0"
    reserved = {node.name for node in graph.node}
    units, prepared, functions = [], {}, {}
    for identifier in order:
        record = by_id[identifier]
        if (tuple(record["live_in"]) != analysis.boundary(record["covers"]).live_in
                or tuple(record["live_out"]) != analysis.boundary(record["covers"]).live_out):
            raise ValueError("candidate boundary does not match source")
        artifact = graph_pb2.GraphDef.FromString(pool.checked_path(record["graph"]).read_bytes())
        arguments = {tensor_name(target).node: original for original, target in record["artifact_inputs"].items()}
        if any(tensor_name(target).port != 0 for target in record["artifact_inputs"].values()):
            raise ValueError("artifact input must be a Placeholder output")
        computation = [node for node in artifact.node if node.name not in arguments]
        if (len(computation) != 1 or len(record["execution_nodes"]) != 1
                or computation[0].name != record["execution_nodes"][0]
                or any(node.op != "Placeholder" for node in artifact.node if node.name in arguments)):
            raise ValueError("expected one execution node and boundary Placeholders")
        prefix = "ilpfusion_" + identifier
        while prefix in reserved:
            prefix += "_"
        reserved.add(prefix)
        names = {computation[0].name: prefix}
        for original, target in record["artifact_outputs"].items():
            tensor = tensor_name(target, explicit=True)
            if tensor.node not in names or original in providers:
                raise ValueError("ambiguous or missing tensor provider")
            providers[original] = "%s:%d" % (names[tensor.node], tensor.port)
        for function in artifact.library.function:
            name = function.signature.name
            data = function.SerializeToString(deterministic=True)
            if name in functions and functions[name] != data:
                raise ValueError("FunctionDef name collision")
            if name not in functions:
                graph.library.function.append(function)
                functions[name] = data
        prepared[identifier] = (record, computation[0], arguments, names)
    # Collect every provider before rewiring. No source nodes are deleted in place.
    for identifier in order:
        record, original, arguments, names = prepared[identifier]
        node = graph.node.add()
        node.CopyFrom(original)
        node.name = names[original.name]
        inputs = []
        for value in original.input:
            tensor = tensor_name(value)
            if tensor.node not in arguments or tensor.port != 0:
                raise ValueError("unexpected artifact dependency")
            source_tensor = arguments[tensor.node]
            if source_tensor not in providers:
                raise ValueError("no provider for " + source_tensor)
            inputs.append(providers[source_tensor])
        node.input[:] = inputs
        if record["kind"] != "instruction":
            node.attr["_XlaCompile"].b = False
        units.append({"id": identifier, "kind": record["kind"], "covers": record["covers"],
                      "execution_node": node.name, "op": node.op, "live_in": inputs,
                      "live_out": [providers[name] for name in record["live_out"]]})
    outputs = {name: providers[target] for name, target in analysis.fetch_map.items()}
    imported = tf.Graph()
    with imported.as_default():
        tf.import_graph_def(graph, name="")
    for original, target in outputs.items():
        expected = analysis.tensors[analysis.fetch_map[original]]
        actual = imported.get_tensor_by_name(target)
        if tuple(actual.shape.as_list()) != expected.shape or actual.dtype.name != expected.dtype:
            raise ValueError("rewritten output ABI mismatch")
    return graph, {"outputs": outputs, "units": units, "operators": list(problem.operators),
                   "inputs": analysis.feed_specs, "tensor_providers": providers}, normalized


def materialize(pool_path, problem_path, solution_path, validation_path, output_dir, cost_path=None):
    configure_tensorflow()
    pool = CandidatePool(pool_path)
    problem = PartitionProblem.load(problem_path)
    solution = json.loads(Path(solution_path).read_text())
    graph, data, normalized = compose(pool, problem, solution, validation_path, cost_path)
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("materialization output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(output_dir / "verification.json", {"passed": False, "status": "incomplete"})
    (output_dir / "optimized.pb").write_bytes(graph.SerializeToString(deterministic=True))
    (output_dir / "reference.pb").write_bytes(normalized.SerializeToString(deterministic=True))
    shutil.copyfile(pool.checked_path(pool.data["feeds"]), output_dir / "feeds.npz")
    for name, path in (("problem.json", problem_path), ("solution.json", solution_path),
                       ("candidate_validation.json", validation_path)):
        shutil.copyfile(path, output_dir / name)
    manifest = {"artifact_schema_version": 1, "coverage_mode": "partition", "runtime": RUNTIME,
                "graph": {"path": "optimized.pb", "sha256": sha256(output_dir / "optimized.pb")},
                "feeds": {"path": "feeds.npz", "sha256": sha256(output_dir / "feeds.npz")},
                "pool_sha256": pool.sha256, "context_sha256": problem.context_sha256,
                "problem_sha256": problem.sha256, "solution_sha256": sha256(solution_path),
                "original_graph_sha256": pool.data["source"]["sha256"],
                "selected_ids": solution["selected_ids"], "solver_status": solution["status"],
                "predicted_cost_us": solution["predicted_cost_us"], "cost_source": problem.cost_source,
                "verification": "verification.json", **data}
    if problem.cost_source == "nsys_gpu":
        profile_dir = output_dir / "profiling"
        profile_dir.mkdir()
        cost_path = Path(cost_path).resolve()
        shutil.copyfile(cost_path, profile_dir / "costs.json")
        costs = json.loads(cost_path.read_text())
        for entry in costs["measurements"].values():
            relative = Path(entry["path"]).parent
            shutil.copytree(cost_path.parent / relative, profile_dir / relative)
        manifest["profile_costs"] = {"path": "profiling/costs.json", "sha256": sha256(profile_dir / "costs.json")}
        manifest["profile_evidence"] = problem.profile_evidence
    write_manifest(output_dir / "manifest.json", manifest)
    reference_units = [{"id": "original_" + node.name, "kind": "original", "covers": [node.name],
                        "execution_node": node.name, "op": node.op, "live_in": list(node.input),
                        "live_out": [node.name + ":0"]}
                       for node in normalized.node if node.name in problem.operators]
    reference = {**manifest, "graph": {"path": "reference.pb", "sha256": sha256(output_dir / "reference.pb")},
                 "units": reference_units, "outputs": pool.analysis["fetch_map"],
                 "selected_ids": [unit["id"] for unit in reference_units], "solver_status": "reference",
                 "predicted_cost_us": None, "cost_source": None,
                 "tensor_providers": {info["name"]: info["name"] for info in pool.analysis["tensors"]}}
    write_manifest(output_dir / "reference.manifest.json", reference)
    for label, filename in (("reference", "reference.manifest.json"), ("optimized", "manifest.json")):
        env = dict(os.environ)
        env["XLA_FLAGS"] = "--xla_dump_to=%s --xla_dump_hlo_as_text" % (output_dir / "hlo")
        with (output_dir / (label + ".log")).open("w") as log:
            subprocess.run([sys.executable, "-m", "ilpfusion.benchmark.run_artifact",
                            "--manifest", str(output_dir / filename), "--output-dir", str(output_dir / label),
                            "--warmup", "2", "--iterations", "3"],
                           check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
    report = compare_files(output_dir / "reference/outputs.npz", output_dir / "optimized/outputs.npz",
                           strict_max_abs=1e-4)
    modules = sorted(path.name for path in (output_dir / "hlo").glob("*gpu_after_optimizations.txt"))
    compiled = {unit["op"] for unit in data["units"] if unit["kind"] == "instruction"}
    if any(not any(name in module for module in modules) for name in compiled):
        raise RuntimeError("missing compiled GPU HLO for a selected XLA function")
    report.update({"status": "completed", "problem_sha256": problem.sha256,
                   "pool_sha256": pool.sha256, "hlo_modules": modules, "cost_source": problem.cost_source})
    write_manifest(output_dir / "verification.json", report)
    if not report["passed"]:
        raise RuntimeError("materialized graph is not numerically equivalent")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--problem", required=True)
    parser.add_argument("--solution", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--costs", help="required for nsys_gpu plans; includes original device trace evidence")
    args = parser.parse_args()
    print(json.dumps(materialize(args.pool, args.problem, args.solution, args.validation, args.output_dir, args.costs), indent=2))


if __name__ == "__main__":
    main()
