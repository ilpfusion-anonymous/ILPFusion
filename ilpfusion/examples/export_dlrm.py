"""Fixed-batch synthetic DLRM inference: embeddings, dot interaction, two MLPs.

All weights are frozen Consts. This is a reproducible untrained architecture
example, not a trained Criteo model or an accuracy benchmark.
"""

import argparse
import json
import os
from pathlib import Path

def export(directory, batch=128, seed=2026):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive fixed integer")
    os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
    import tensorflow as tf
    if not tf.__version__.startswith("2.12."):
        raise RuntimeError("DLRM export requires TF 2.12.x")
    import numpy as np

    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("model output directory must be empty")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cardinalities, dimension = [128, 192, 256, 320], 16
    graph = tf.Graph()
    feed_values = {"dense:0": rng.normal(0, 1, [batch, 13]).astype(np.float32)}
    numpy_dense = feed_values["dense:0"]
    with graph.as_default(), tf.device("/GPU:0"):
        dense = tf.compat.v1.placeholder(tf.float32, [batch, 13], name="dense")

        def mlp(value, reference, widths, scope, final_sigmoid=False):
            for index, width in enumerate(widths):
                incoming = value.shape.as_list()[1]
                weight = rng.normal(0, 1 / np.sqrt(incoming), [incoming, width]).astype(np.float32)
                bias = rng.normal(0, 0.01, [width]).astype(np.float32)
                with tf.name_scope(scope + "/layer_%d" % index):
                    value = tf.matmul(value, tf.constant(weight, name="weight"), name="matmul")
                    value = tf.nn.bias_add(value, tf.constant(bias, name="bias_value"), name="bias")
                    reference = reference @ weight + bias
                    if index != len(widths) - 1 or not final_sigmoid:
                        value = tf.nn.relu(value, name="relu")
                        reference = np.maximum(reference, 0)
                    else:
                        value = tf.math.sigmoid(value, name="sigmoid")
                        reference = 1 / (1 + np.exp(-reference))
            return value, reference

        bottom, numpy_bottom = mlp(dense, numpy_dense, [32, dimension], "bottom")
        embeddings, numpy_embeddings = [], []
        for index, cardinality in enumerate(cardinalities):
            name = "ids_%d" % index
            ids = rng.integers(0, cardinality, [batch], dtype=np.int32)
            table = rng.normal(0, 0.15, [cardinality, dimension]).astype(np.float32)
            feed_values[name + ":0"] = ids
            placeholder = tf.compat.v1.placeholder(tf.int32, [batch], name=name)
            embeddings.append(tf.gather(tf.constant(table, name="table_%d" % index), placeholder,
                                        axis=0, name="embedding_%d" % index))
            numpy_embeddings.append(table[ids])
        fields = tf.stack([bottom] + embeddings, axis=1, name="interaction/stack")
        dots = tf.matmul(fields, fields, transpose_b=True, name="interaction/dots")
        fields_count = 1 + len(cardinalities)
        flat = tf.reshape(dots, [batch, fields_count * fields_count], name="interaction/flatten")
        lower = np.asarray([i * fields_count + j for i in range(fields_count) for j in range(i)], np.int32)
        interaction = tf.gather(flat, tf.constant(lower, name="interaction/lower_indices"),
                                axis=1, name="interaction/lower_triangle")
        top_input = tf.concat([bottom, interaction], axis=1, name="interaction/concat")
        numpy_fields = np.stack([numpy_bottom] + numpy_embeddings, axis=1)
        numpy_dots = numpy_fields @ np.swapaxes(numpy_fields, 1, 2)
        numpy_top = np.concatenate([numpy_bottom, numpy_dots.reshape(batch, -1)[:, lower]], axis=1)
        output, reference = mlp(top_input, numpy_top, [32, 1], "top", final_sigmoid=True)
        tf.identity(output, name="prediction")
    metadata = {"model": "synthetic_fixed_batch_dlrm", "batch": batch, "seed": seed,
                "trained": False, "dense_features": 13, "cardinalities": cardinalities,
                "embedding_dim": dimension, "bottom_mlp": [13, 32, 16], "top_mlp": [26, 32, 1],
                "interaction": "strict lower-triangle pairwise dot products; exclude self-interactions"}
    return write_model(directory, graph, feed_values, reference, metadata)


def write_model(directory, graph, feed_values, reference, metadata):
    import numpy as np

    definition = graph.as_graph_def(add_shapes=True)
    for node in definition.node:
        node.device = "/device:GPU:0"
    (directory / "model.pb").write_bytes(definition.SerializeToString(deterministic=True))
    np.savez(directory / "feeds.npz", **feed_values)
    outputs = reference if isinstance(reference, dict) else {"prediction:0": reference}
    np.savez(directory / "numpy_reference.npz", **{name: value.astype(np.float32) for name, value in outputs.items()})
    specification = {**metadata,
                     "graph": "model.pb", "feeds": "feeds.npz", "fetches": list(outputs),
                     "feed_specs": {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                    for name, value in feed_values.items()},
                     "op_counts": {op: sum(n.op == op for n in definition.node) for op in sorted({n.op for n in definition.node})}}
    (directory / "model.json").write_text(json.dumps(specification, indent=2) + "\n")
    return specification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(export(args.output_dir, args.batch, args.seed), indent=2))


if __name__ == "__main__":
    main()
