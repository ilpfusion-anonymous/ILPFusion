"""Synthetic, fixed-length BERT-Base inference with a NumPy reference."""

from dataclasses import asdict, dataclass
from pathlib import Path

from ilpfusion.examples.export_dlrm import write_model


@dataclass(frozen=True)
class BertConfig:
    layers: int = 12
    hidden_size: int = 768
    heads: int = 12
    intermediate_size: int = 3072
    vocabulary_size: int = 30522


SEQUENCE_LENGTH = 128


def export(directory, batch, seed=2026, *, config=BertConfig()):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive fixed integer")
    if (min(config.layers, config.hidden_size, config.heads, config.intermediate_size) < 1
            or config.hidden_size % config.heads or config.vocabulary_size <= 101):
        raise ValueError("invalid BERT dimensions")
    import numpy as np
    import tensorflow as tf

    if not tf.__version__.startswith("2.12."):
        raise RuntimeError("BERT export requires TF 2.12.x")
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("model output directory must be empty")
    directory.mkdir(parents=True, exist_ok=True)

    seq, hidden, heads = SEQUENCE_LENGTH, config.hidden_size, config.heads
    head_width = hidden // heads
    weight_seed, input_seed = np.random.SeedSequence(seed).spawn(2)
    weights_rng = np.random.default_rng(weight_seed)
    inputs_rng = np.random.default_rng(input_seed)

    tokens = inputs_rng.integers(1, config.vocabulary_size, (batch, seq), dtype=np.int32)
    tokens[:, 0] = 101  # CLS
    positions = np.broadcast_to(np.arange(seq, dtype=np.int32), tokens.shape)
    lengths = inputs_rng.integers(seq // 2, seq + 1, (batch, 1))
    padded = positions >= lengths
    tokens[padded] = 0
    segments = ((positions >= lengths // 2) & ~padded).astype(np.int32)
    mask = np.where(padded[:, None, None, :], np.float32(-10000), np.float32(0))
    feeds = {"token_ids:0": tokens, "segment_ids:0": segments, "position_ids:0": positions,
             "attention_bias:0": mask}

    def normal(shape, stddev):
        return weights_rng.standard_normal(shape, dtype=np.float32) * np.float32(stddev)

    def dense(x, reference, size, name):
        with tf.name_scope(name):
            kernel = normal((reference.shape[-1], size), 0.02)
            bias = normal((size,), 0.01)
            value = tf.matmul(x, tf.constant(kernel, name="weight"), name="matmul")
            return (tf.nn.bias_add(value, tf.constant(bias, name="bias_value"), name="bias"),
                    reference @ kernel + bias)

    def layer_norm(x, reference, name):
        with tf.name_scope(name):
            gamma = 1 + normal((hidden,), 0.01)
            beta = normal((hidden,), 0.01)
            centered = x - tf.reduce_mean(x, axis=-1, keepdims=True)
            variance = tf.reduce_mean(centered * centered, axis=-1, keepdims=True)
            centered_ref = reference - reference.mean(axis=-1, keepdims=True)
            variance_ref = np.mean(np.square(centered_ref), axis=-1, keepdims=True)
            epsilon = np.float32(1e-12)
            return (centered * tf.math.rsqrt(variance + epsilon) * tf.constant(gamma) + tf.constant(beta),
                    centered_ref / np.sqrt(variance_ref + epsilon) * gamma + beta)

    def self_attention(x, reference, mask_tensor):
        projections, reference_projections = [], []
        for name in ("query", "key", "value"):
            tensor, array = dense(x, reference, hidden, name)
            shape = (batch, seq, heads, head_width)
            projections.append(tf.transpose(tf.reshape(tensor, shape), [0, 2, 1, 3], name=name + "_heads"))
            reference_projections.append(array.reshape(shape).transpose(0, 2, 1, 3))
        q, k, v = projections
        qr, kr, vr = reference_projections
        scale = np.float32(head_width ** -0.5)
        scores = tf.matmul(q, k, transpose_b=True, name="query_key") * scale + mask_tensor
        ref_scores = (qr @ kr.swapaxes(-1, -2)) * scale + mask
        logits = tf.reshape(scores, [batch * heads * seq, seq])
        probabilities = tf.reshape(tf.nn.softmax(logits), [batch, heads, seq, seq])
        exponents = np.exp(ref_scores - ref_scores.max(axis=-1, keepdims=True))
        ref_probabilities = exponents / exponents.sum(axis=-1, keepdims=True)
        context = tf.matmul(probabilities, v, name="context")
        result = tf.reshape(tf.transpose(context, [0, 2, 1, 3]), [batch * seq, hidden])
        context_ref = (ref_probabilities @ vr).transpose(0, 2, 1, 3).reshape(batch * seq, hidden)
        return dense(result, context_ref, hidden, "output")

    def gelu(x, reference):
        # Original Google BERT uses the tanh approximation.
        scale, cubic = np.float32(np.sqrt(2 / np.pi)), np.float32(0.044715)
        return (0.5 * x * (1 + tf.tanh(scale * (x + cubic * (x * x * x)))),
                0.5 * reference * (1 + np.tanh(scale * (reference + cubic * np.power(reference, 3)))))

    graph = tf.Graph()
    with graph.as_default(), tf.device("/GPU:0"):
        inputs = {name[:-2]: tf.compat.v1.placeholder(tf.as_dtype(value.dtype), value.shape, name=name[:-2])
                  for name, value in feeds.items()}
        with tf.name_scope("embeddings"):
            gathered, reference_gathered = [], []
            for kind, size in (("token", config.vocabulary_size), ("segment", 2), ("position", 512)):
                table = normal((size, hidden), 0.02)
                ids = kind + "_ids"
                gathered.append(tf.gather(tf.constant(table, name=kind + "_table"), inputs[ids], name=kind + "_lookup"))
                reference_gathered.append(table[feeds[ids + ":0"]])
            # Express the three-way embedding sum as an explicit structural region for the planner.
            embeddings = tf.reduce_sum(tf.stack(gathered, axis=0, name="pack"), axis=0, name="sum")
            reference = sum(reference_gathered)
            x, reference = layer_norm(tf.reshape(embeddings, [batch * seq, hidden]),
                                      reference.reshape(batch * seq, hidden), "norm")

        for index in range(config.layers):
            with tf.name_scope("encoder/layer_%d" % index):
                with tf.name_scope("attention"):
                    a, a_ref = self_attention(x, reference, inputs["attention_bias"])
                x, reference = layer_norm(x + a, reference + a_ref, "attention_norm")
                h, h_ref = dense(x, reference, config.intermediate_size, "intermediate")
                h, h_ref = gelu(h, h_ref)
                f, f_ref = dense(h, h_ref, hidden, "output")
                x, reference = layer_norm(x + f, reference + f_ref, "output_norm")

        sequence = tf.reshape(x, [batch, seq, hidden], name="prediction")
        sequence_ref = reference.reshape(batch, seq, hidden)
        pooled, pooled_ref = dense(tf.gather(sequence, 0, axis=1, name="cls"), sequence_ref[:, 0], hidden, "pooler")
        tf.tanh(pooled, name="pooled_output")

    groups = [{"gathers": ["embeddings/" + kind + "_lookup" for kind in ("token", "segment", "position")],
               "pack": "embeddings/pack", "sum": "embeddings/sum"}]
    metadata = {"model": "synthetic_fixed_length_bert", "batch": batch, "seed": seed, "trained": False,
                "sequence_length": seq, **asdict(config), "embedding_xla_groups": groups}
    outputs = {"prediction:0": sequence_ref, "pooled_output:0": np.tanh(pooled_ref)}
    return write_model(directory, graph, feeds, outputs, metadata)
