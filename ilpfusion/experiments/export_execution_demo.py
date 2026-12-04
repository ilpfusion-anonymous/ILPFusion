"""Export hand-written execution plans for the first implementation milestone.

This is deliberately a fixed toy exporter, not a generic materializer or ILP
selection. Run the exported manifests with benchmark.run_artifact in new Python
processes. No Python function registry is required by the exported files.
"""

import argparse
import json
from pathlib import Path

from ilpfusion.benchmark.artifact import RUNTIME, sha256, write_manifest
from ilpfusion.benchmark.runtime import configure_tensorflow


SHAPES = {"m": 4, "k": 16, "n": 8}


def build_graph(plan, m, k, n):
    from tensorflow.core.framework import graph_pb2
    from ilpfusion.backends.tensorflow_ops import float_op, matmul, placeholder, xla_epilogue

    if plan not in {"unfused", "pattern_xla", "matmul_xla", "relu_unfused", "relu_pattern"}:
        raise ValueError("unknown manual plan")
    graph = graph_pb2.GraphDef()
    relu = plan.startswith("relu_")
    shapes = {"x:0": [m, k], "w:0": [k, n], "b:0": [n]}
    if not relu:
        shapes["scale:0"] = [m, n]
    graph.node.extend(placeholder(name[:-2], shape) for name, shape in shapes.items())
    units = []

    def unit(identifier, kind, covers, execution_node, op, live_in, live_out):
        units.append({"id": identifier, "kind": kind, "covers": covers,
                      "execution_node": execution_node, "op": op,
                      "live_in": live_in, "live_out": live_out})

    fused = plan in {"pattern_xla", "relu_pattern"}
    mm_inputs = ["x:0", "w:0", "b:0"] if fused else ["x:0", "w:0"]
    graph.node.append(matmul("mm", mm_inputs,
                             "Relu" if plan == "relu_pattern" else "BiasAdd" if fused else None))
    mm_covers = ["mm", "bias", "out"] if plan == "relu_pattern" else ["mm", "bias"] if fused else ["mm"]
    unit("n1" if fused else "m_mm", "pattern" if fused else "original",
         mm_covers, "mm", "_FusedMatMul" if fused else "MatMul", mm_inputs, ["mm:0"])
    value = "mm:0"
    if plan == "matmul_xla":
        inputs = [value, "b:0", "scale:0"]
        function = xla_epilogue(graph, "epilogue", inputs, [[m, n], [n], [m, n]], True)
        unit("k1", "instruction", ["bias", "sigmoid", "out"], "epilogue", function, inputs, ["epilogue:0"])
        output = "epilogue:0"
    elif plan == "pattern_xla":
        inputs = [value, "scale:0"]
        function = xla_epilogue(graph, "epilogue", inputs, [[m, n], [m, n]], False)
        unit("k2", "instruction", ["sigmoid", "out"], "epilogue", function, inputs, ["epilogue:0"])
        output = "epilogue:0"
    elif plan == "relu_pattern":
        output = value
    else:
        bias = float_op("bias", "BiasAdd", [value, "b:0"])
        bias.attr["data_format"].s = b"NHWC"
        graph.node.append(bias)
        unit("m_bias", "original", ["bias"], "bias", "BiasAdd", [value, "b:0"], ["bias:0"])
        if relu:
            graph.node.append(float_op("out", "Relu", ["bias:0"]))
            unit("m_out", "original", ["out"], "out", "Relu", ["bias:0"], ["out:0"])
        else:
            graph.node.append(float_op("sigmoid", "Sigmoid", ["bias:0"]))
            graph.node.append(float_op("out", "Mul", ["sigmoid:0", "scale:0"]))
            unit("m_sigmoid", "original", ["sigmoid"], "sigmoid", "Sigmoid", ["bias:0"], ["sigmoid:0"])
            unit("m_out", "original", ["out"], "out", "Mul", ["sigmoid:0", "scale:0"], ["out:0"])
        output = "out:0"
    return graph, shapes, {"out:0": output}, units


def export(directory, m=4, k=16, n=8, seed=123, scale=0.1):
    if min(m, k, n) < 1:
        raise ValueError("all dimensions must be positive")
    import math
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("input scale must be finite and positive")
    configure_tensorflow()
    import numpy as np

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    common_shapes = {"x:0": [m, k], "w:0": [k, n], "b:0": [n], "scale:0": [m, n]}
    feeds = {name: rng.normal(0, scale, shape).astype(np.float32) for name, shape in common_shapes.items()}
    np.savez(directory / "feeds.npz", **feeds)
    np.savez(directory / "relu_feeds.npz", **{name: feeds[name] for name in ("x:0", "w:0", "b:0")})
    manifests = []
    graphs = {}
    for plan in ("unfused", "pattern_xla", "matmul_xla", "relu_unfused", "relu_pattern"):
        graph, shapes, outputs, units = build_graph(plan, m, k, n)
        filename = plan + ".pb"
        (directory / filename).write_bytes(graph.SerializeToString(deterministic=True))
        graphs[plan] = sha256(directory / filename)
        feeds_file = "relu_feeds.npz" if plan.startswith("relu_") else "feeds.npz"
        original_plan = "relu_unfused" if plan.startswith("relu_") else "unfused"
        data = {"artifact_schema_version": 1, "plan": plan, "plan_source": "manual_demo",
                "coverage_mode": "partition", "original_graph_sha256": graphs[original_plan],
                "operators": ["mm", "bias", "out"] if plan.startswith("relu_")
                             else ["mm", "bias", "sigmoid", "out"],
                "graph": {"path": filename, "sha256": graphs[plan]},
                "feeds": {"path": feeds_file, "sha256": sha256(directory / feeds_file)},
                "inputs": {name: {"shape": shape, "dtype": "float32"} for name, shape in shapes.items()},
                "outputs": outputs, "units": units, "runtime": RUNTIME,
                "data_generation": {"seed": seed, "scale": scale},
                "cost_model": None, "solver_solution": None}
        manifest_name = plan + ".manifest.json"
        write_manifest(directory / manifest_name, data)
        manifests.append(manifest_name)
    return manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--m", type=int, default=SHAPES["m"])
    parser.add_argument("--k", type=int, default=SHAPES["k"])
    parser.add_argument("--n", type=int, default=SHAPES["n"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--scale", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(export(args.output_dir, args.m, args.k, args.n, args.seed, args.scale), indent=2))


if __name__ == "__main__":
    main()
