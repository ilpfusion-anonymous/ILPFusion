"""Export the attached DLRM variants as fixed-batch inference graphs."""

import os
from pathlib import Path

from ilpfusion.examples.export_dlrm import write_model


ORIGINAL_DEFAULTS = dict(categorical_features=26, embedding_table_size=4096,
                         bottom_mlp_units=(512, 256, 128), top_mlp_units=(1024, 512, 256, 128, 1))


def export(directory, batch=128, seed=2026):
    return _export(directory, batch, seed, 8, [1000] * 5, (64, 32), (128, 64, 1), scalar_interaction=False)


def export_original(directory, batch=128, seed=2026, *, categorical_features=ORIGINAL_DEFAULTS["categorical_features"],
                    embedding_table_size=ORIGINAL_DEFAULTS["embedding_table_size"],
                    bottom_mlp_units=ORIGINAL_DEFAULTS["bottom_mlp_units"],
                    top_mlp_units=ORIGINAL_DEFAULTS["top_mlp_units"], parameter_seed_batch=None):
    if any(type(value) is not int or value < 1 for value in (categorical_features, embedding_table_size)):
        raise ValueError("categorical feature count and embedding table size must be positive integers")
    return _export(directory, batch, seed, 16, [embedding_table_size] * categorical_features,
                   bottom_mlp_units, top_mlp_units, scalar_interaction=True, parameter_seed_batch=parameter_seed_batch)


def _export(directory, batch, seed, embedding_dim, cardinalities, bottom_widths, top_widths, *, scalar_interaction,
            parameter_seed_batch=None):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive fixed integer")
    if not bottom_widths or not top_widths or any(type(width) is not int or width < 1
                                                  for width in (*bottom_widths, *top_widths)):
        raise ValueError("each MLP needs at least one layer with positive integer widths")
    if top_widths[-1] != 1:
        raise ValueError("the final top MLP layer must have one sigmoid output")
    os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
    import numpy as np
    import tensorflow as tf

    if not tf.__version__.startswith("2.12."):
        raise RuntimeError("DLRM export requires TF 2.12.x")
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("model output directory must be empty")
    directory.mkdir(parents=True, exist_ok=True)

    dense_features = 13
    epsilon = np.float32(1e-3)
    rng = np.random.default_rng(seed)
    bias_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    seed_batch = batch if parameter_seed_batch is None else parameter_seed_batch
    seeded_dense = rng.normal(size=(seed_batch, dense_features))
    # The historical checkpoint used the same RNG for weights and batch-128 feeds.
    # Consume those original draws while using a separate RNG for benchmark feeds.
    feed_rng = None if parameter_seed_batch is None else np.random.default_rng(np.random.SeedSequence([seed, 2]))
    dense_values = seeded_dense if feed_rng is None else feed_rng.normal(size=(batch, dense_features))
    feeds = {"dense:0": dense_values.astype(np.float32)}
    graph = tf.Graph()

    def linear(value, reference, width):
        incoming = reference.shape[-1]
        limit = np.sqrt(6 / (incoming + width))
        weights = rng.uniform(-limit, limit, (incoming, width)).astype(np.float32)
        # Keep the inputs and other parameters reproducible across bias initializers.
        bias = (bias_rng.normal(0, 0.01, width).astype(np.float32) if scalar_interaction
                else np.zeros(width, dtype=np.float32))
        result = tf.matmul(value, tf.constant(weights, name="weight"), name="matmul")
        result = tf.nn.bias_add(result, tf.constant(bias, name="bias_value"), name="bias")
        return result, reference @ weights + bias

    def batchnorm(value, reference, width):
        # Synthetic frozen statistics and affine parameters exercise inference BN.
        mean = rng.normal(0, 0.1, width).astype(np.float32)
        variance = rng.uniform(0.5, 1.5, width).astype(np.float32)
        gamma = rng.uniform(0.8, 1.2, width).astype(np.float32)
        beta = rng.normal(0, 0.05, width).astype(np.float32)
        with tf.name_scope("batchnorm"):
            if scalar_interaction:
                # Export TensorFlow's inference BN expression before any parameter folding.
                value = tf.nn.batch_normalization(
                    value, tf.constant(mean, name="moving_mean"), tf.constant(variance, name="moving_variance"),
                    tf.constant(beta, name="beta"), tf.constant(gamma, name="gamma"), epsilon, name="inference")
            else:
                scale = gamma / np.sqrt(variance + epsilon)
                offset = beta - mean * scale
                scaled = tf.multiply(value, tf.constant(scale, name="scale"), name="mul")
                value = tf.add(scaled, tf.constant(offset, name="offset"), name="add")
        reference = gamma * ((reference - mean) / np.sqrt(variance + epsilon)) + beta
        return value, reference

    def mlp(value, reference, widths, scope, sigmoid_output=False):
        for index, width in enumerate(widths):
            last = index == len(widths) - 1
            with tf.name_scope("%s/layer_%d" % (scope, index)):
                value, reference = linear(value, reference, width)
                if last and sigmoid_output:
                    value = tf.math.sigmoid(value, name="sigmoid")
                    reference = 1 / (1 + np.exp(-reference))
                else:
                    value = tf.nn.relu(value, name="relu")
                    reference = np.maximum(reference, 0)
                if not last:
                    value, reference = batchnorm(value, reference, width)
        return value, reference

    with graph.as_default(), tf.device("/GPU:0"):
        dense = tf.compat.v1.placeholder(tf.float32, [batch, dense_features], name="dense")
        bottom, numpy_bottom = mlp(dense, feeds["dense:0"], bottom_widths, "bottom")
        with tf.name_scope("dense_projection"):
            projection, numpy_projection = linear(bottom, numpy_bottom, embedding_dim)

        fields, numpy_fields = [projection], [numpy_projection]
        if scalar_interaction:
            fields[0] = tf.reshape(projection, [batch, 1, embedding_dim], name="dense_projection/field")
        for index, cardinality in enumerate(cardinalities):
            name = "ids_%d" % index
            seeded_ids = rng.integers(0, cardinality, (seed_batch, 1), dtype=np.int32)
            ids = seeded_ids if feed_rng is None else feed_rng.integers(0, cardinality, (batch, 1), dtype=np.int32)
            feeds[name + ":0"] = ids
            indices = tf.compat.v1.placeholder(tf.int32, [batch, 1], name=name)
            with tf.name_scope("embedding_%d" % index):
                table = rng.uniform(-0.05, 0.05, (cardinality, embedding_dim)).astype(np.float32)
                lookup = tf.gather(tf.constant(table, name="table"), indices, axis=0, name="lookup")
                field = lookup if scalar_interaction else tf.reshape(lookup, [batch, embedding_dim], name="single_lookup")
                fields.append(field)
            numpy_fields.append(table[ids[:, 0]])

        field_count = len(fields)
        pairs = [(i, j) for i in range(field_count) for j in range(i, field_count)]
        with tf.name_scope("interaction"):
            if scalar_interaction:
                # DLRMOriginal inherits dense_projection from DLRM.call. Pool the
                # projected dense field and all embeddings along their vector axis.
                vectors = tf.concat(fields, axis=1, name="fields")
                weights = tf.constant(1 / embedding_dim, shape=[embedding_dim, 1], dtype=tf.float32,
                                      name="mean_weights")
                stacked = tf.matmul(vectors, weights, name="field_means")
            else:
                stacked = tf.stack(fields, axis=1, name="stack")
            dots = tf.matmul(stacked, stacked, transpose_b=True, name="dots")
            flat = tf.reshape(dots, [batch, field_count ** 2], name="flatten")
            upper = tf.constant([i * field_count + j for i, j in pairs], dtype=tf.int32, name="upper_indices")
            interaction = tf.gather(flat, upper, axis=1, name="upper_triangle")
            top_input = tf.concat([interaction, bottom], axis=1, name="concat")

        if scalar_interaction:
            scalar_fields = [value.mean(axis=1, keepdims=True) for value in numpy_fields]
            numpy_interactions = [scalar_fields[i] * scalar_fields[j] for i, j in pairs]
        else:
            numpy_interactions = [np.sum(numpy_fields[i] * numpy_fields[j], axis=1, keepdims=True) for i, j in pairs]
        numpy_top_input = np.concatenate([*numpy_interactions, numpy_bottom], axis=1)
        output, reference = mlp(top_input, numpy_top_input, top_widths, "top", sigmoid_output=True)
        tf.identity(output, name="prediction")

    variant = "original" if scalar_interaction else "accurate"
    interaction = "products of per-field means" if scalar_interaction else "pairwise dot products"
    batchnorm_lowering = ("tf.nn.batch_normalization with separate gamma, beta, moving mean and variance"
                          if scalar_interaction else "Mul and Add with frozen synthetic statistics after ReLU")
    metadata = {"model": "synthetic_fixed_batch_dlrm_%s_batchnorm" % variant, "batch": batch, "seed": seed,
                "trained": False, "dense_features": dense_features, "cardinalities": cardinalities,
                "embedding_dim": embedding_dim, "bottom_mlp": [dense_features, *bottom_widths],
                "top_mlp": [len(pairs) + bottom_widths[-1], *top_widths], "num_embeddings_per_feature": 1,
                "interaction": "row-major upper-triangle %s, including self-interactions" % interaction,
                "batchnorm": {"layers": len(bottom_widths) + len(top_widths) - 2, "epsilon": float(epsilon),
                              "lowering": batchnorm_lowering},
                "dropout": "disabled for inference"}
    if scalar_interaction:
        metadata["dense_bias_initializer"] = {"distribution": "normal", "mean": 0, "stddev": 0.01}
    if parameter_seed_batch is not None:
        metadata["parameter_seed_batch"] = parameter_seed_batch
    return write_model(directory, graph, feeds, reference, metadata)
