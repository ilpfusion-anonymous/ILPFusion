"""A frozen toy with Const, IdentityN ports, aliases and multiple model fetches."""

import argparse
import json
from pathlib import Path

from ilpfusion.benchmark.runtime import configure_tensorflow


def export(directory):
    tf = configure_tensorflow()
    import numpy as np
    from ilpfusion.backends.tensorflow_ops import node, float_op
    from ilpfusion.experiments.export_execution_demo import build_graph

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    graph, shapes, _, _ = build_graph("unfused", 4, 16, 8)
    rng = np.random.default_rng(321)
    feeds = {name: rng.normal(0, 0.2, shape).astype(np.float32) for name, shape in shapes.items()}
    bias = next(n for n in graph.node if n.name == "b")
    bias.op = "Const"
    bias.attr.clear()
    bias.attr["dtype"].type = tf.float32.as_datatype_enum
    bias.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(feeds.pop("b:0")))
    route = node("route", "IdentityN", ["x:0", "w:0"])
    route.attr["T"].list.type.extend([tf.float32.as_datatype_enum] * 2)
    graph.node.extend([route, float_op("alias_out", "Identity", ["out:0"])])
    next(n for n in graph.node if n.name == "mm").input[:] = ["route:0", "route:1"]
    (directory / "source.pb").write_bytes(graph.SerializeToString(deterministic=True))
    np.savez(directory / "feeds.npz", **feeds)
    specification = {"graph": "source.pb", "feeds": "feeds.npz",
                     "fetches": ["bias:0", "sigmoid:0", "alias_out:0", "route:1"]}
    (directory / "model.json").write_text(json.dumps(specification, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    export(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
