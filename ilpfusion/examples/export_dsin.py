"""Fixed-shape synthetic DSIN inference based on Feng et al. (IJCAI 2019)."""

from pathlib import Path

from ilpfusion.examples.export_dlrm import write_model


def export(directory, batch, seed=2026):
    if type(batch) is not int or batch < 1:
        raise ValueError("batch must be a positive fixed integer")
    import numpy as np
    import tensorflow as tf

    if not tf.__version__.startswith("2.12."):
        raise RuntimeError("DSIN export requires TF 2.12.x")
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("model output directory must be empty")
    directory.mkdir(parents=True, exist_ok=True)

    sessions, length, heads, head_width = 3, 8, 2, 8
    width = heads * head_width
    graphs = tf.Graph()
    weights_rng, feeds_rng = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)]
    feeds = {}

    def ids(name, shape, size):
        values = feeds_rng.integers(0, size, shape, dtype=np.int32)
        feeds[name + ":0"] = values
        return tf.compat.v1.placeholder(tf.int32, shape, name=name), values

    def weight(incoming, outgoing):
        return weights_rng.normal(0, incoming ** -0.5, (incoming, outgoing)).astype(np.float32)

    def linear(x, reference, outgoing, name, bias=False):
        with tf.name_scope(name):
            matrix = weight(reference.shape[-1], outgoing)
            x = tf.matmul(x, tf.constant(matrix, name="weight"), name="matmul")
            reference = reference @ matrix
            if bias:
                offset = weights_rng.normal(0, 0.01, outgoing).astype(np.float32)
                x = tf.nn.bias_add(x, tf.constant(offset, name="bias_value"), name="bias")
                reference += offset
            return x, reference

    def softmax(x, reference, name):
        with tf.name_scope(name):
            flat = tf.reshape(x, [-1, reference.shape[-1]], name="flatten")
            shifted = reference - reference.max(axis=-1, keepdims=True)
            exponent = np.exp(shifted)
            return (tf.reshape(tf.nn.softmax(flat), reference.shape, name="restore"),
                    exponent / exponent.sum(axis=-1, keepdims=True))

    def layer_norm(x, reference, name):
        with tf.name_scope(name):
            centered = x - tf.reduce_mean(x, axis=-1, keepdims=True)
            variance = tf.reduce_mean(centered * centered, axis=-1, keepdims=True)
            centered_ref = reference - reference.mean(axis=-1, keepdims=True)
            variance_ref = (centered_ref * centered_ref).mean(axis=-1, keepdims=True)
            epsilon = np.float32(1e-5)
            return centered * tf.math.rsqrt(variance + epsilon), centered_ref / np.sqrt(variance_ref + epsilon)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def lstm(values, references, reverse, name):
        indices = range(sessions - 1, -1, -1) if reverse else range(sessions)
        with tf.name_scope(name):
            matrix = weight(2 * width, 4 * width)
            kernel = tf.constant(matrix, name="weight")
            bias = weights_rng.normal(0, 0.01, 4 * width).astype(np.float32)
            bias_tensor = tf.constant(bias, name="bias_value")
            peepholes = weights_rng.normal(0, 0.05, (3, width)).astype(np.float32)
            pi, pf, po = [tf.constant(p) for p in peepholes]
            h_ref = c_ref = np.zeros((batch, width), np.float32)
            h = c = tf.constant(h_ref, name="initial_state")
            outputs, output_refs = [], []
            for index in indices:
                with tf.name_scope("session_%d" % index):
                    gates = tf.nn.bias_add(tf.matmul(tf.concat([values[index], h], axis=1), kernel), bias_tensor)
                    i, f, z, o = tf.split(gates, 4, axis=1, name="gates")
                    i_ref, f_ref, z_ref, o_ref = np.split(
                        np.concatenate([references[index], h_ref], axis=1) @ matrix + bias, 4, axis=1)
                    out_gate = tf.sigmoid(o + c * po)
                    out_gate_ref = sigmoid(o_ref + c_ref * peepholes[2])
                    c = tf.sigmoid(f + c * pf) * c + tf.sigmoid(i + c * pi) * tf.tanh(z)
                    c_ref = (sigmoid(f_ref + c_ref * peepholes[1]) * c_ref
                             + sigmoid(i_ref + c_ref * peepholes[0]) * np.tanh(z_ref))
                    h, h_ref = out_gate * tf.tanh(c), out_gate_ref * np.tanh(c_ref)
                    outputs.append(h)
                    output_refs.append(h_ref)
            return (outputs[::-1], output_refs[::-1]) if reverse else (outputs, output_refs)

    def activate(interest, reference, target, target_ref, name):
        with tf.name_scope(name):
            query, query_ref = linear(target, target_ref, reference.shape[-1], "query")
            query = tf.reshape(query, [batch, reference.shape[-1], 1])
            scores = tf.reshape(tf.matmul(interest, query), [batch, sessions])
            score_ref = np.einsum("bsd,bd->bs", reference, query_ref)
            attention, attention_ref = softmax(scores, score_ref, "attention")
            weighted = tf.matmul(tf.reshape(attention, [batch, 1, sessions]), interest)
            return (tf.reshape(weighted, [batch, reference.shape[-1]]),
                    np.einsum("bs,bsd->bd", attention_ref, reference))

    with graphs.as_default(), tf.device("/GPU:0"):
        history_shape = (batch, sessions, length)
        history_item, history_item_ids = ids("history_item_ids", history_shape, 4096)
        history_category, history_category_ids = ids("history_category_ids", history_shape, 512)
        target_item, target_item_ids = ids("target_item_ids", (batch,), 4096)
        target_category, target_category_ids = ids("target_category_ids", (batch,), 512)
        user, user_ids = ids("user_ids", (batch,), 2048)
        items = weights_rng.uniform(-0.15, 0.15, (4096, head_width)).astype(np.float32)
        categories = weights_rng.uniform(-0.15, 0.15, (512, head_width)).astype(np.float32)
        users = weights_rng.uniform(-0.15, 0.15, (2048, width)).astype(np.float32)
        item_table = tf.constant(items, name="item_table")
        category_table = tf.constant(categories, name="category_table")

        def embedding_concat(item, category, name):
            with tf.name_scope(name):
                left = tf.gather(item_table, item, name="item_lookup")
                right = tf.gather(category_table, category, name="category_lookup")
                return tf.concat([left, right], axis=-1, name="embedding_concat")

        history = embedding_concat(history_item, history_category, "history")
        history_ref = np.concatenate([items[history_item_ids], categories[history_category_ids]], axis=-1)
        target = embedding_concat(target_item, target_category, "target")
        target_ref = np.concatenate([items[target_item_ids], categories[target_category_ids]], axis=-1)
        user_profile = tf.gather(tf.constant(users, name="user_table"), user, name="user_lookup")

        bias_shape = [(sessions, 1, 1), (1, length, 1), (1, 1, width)]
        position_bias = sum(weights_rng.normal(0, 0.03, shape).astype(np.float32) for shape in bias_shape)
        history += tf.constant(position_bias, name="bias_encoding")
        history_ref += position_bias

        with tf.name_scope("session_attention"):
            input_heads = tf.split(history, heads, axis=-1, name="heads")
            reference_heads = np.split(history_ref, heads, axis=-1)
            outputs, output_refs = [], []
            for index, (part, part_ref) in enumerate(zip(input_heads, reference_heads)):
                with tf.name_scope("head_%d" % index):
                    q, q_ref = linear(part, part_ref, head_width, "query")
                    k, k_ref = linear(part, part_ref, head_width, "key")
                    v, v_ref = linear(part, part_ref, head_width, "value")
                    scale = np.float32(head_width ** -0.5)
                    scores = tf.matmul(q, k, transpose_b=True) * scale
                    score_ref = (q_ref @ k_ref.swapaxes(-1, -2)) * scale
                    attention, attention_ref = softmax(scores, score_ref, "attention")
                    outputs.append(tf.matmul(attention, v))
                    output_refs.append(attention_ref @ v_ref)
            attention, attention_ref = linear(tf.concat(outputs, axis=-1), np.concatenate(output_refs, axis=-1),
                                              width, "output")
            x, x_ref = layer_norm(history + attention, history_ref + attention_ref, "attention_norm")
            hidden, hidden_ref = linear(x, x_ref, 2 * width, "ffn_hidden", bias=True)
            ffn, ffn_ref = linear(tf.nn.relu(hidden), np.maximum(hidden_ref, 0), width, "ffn_output", bias=True)
            x, x_ref = layer_norm(x + ffn, x_ref + ffn_ref, "ffn_norm")
            interest, interest_ref = tf.reduce_mean(x, axis=2, name="session_mean"), x_ref.mean(axis=2)

        values = [tf.reshape(value, [batch, width]) for value in tf.split(interest, sessions, axis=1)]
        references = [interest_ref[:, i, :] for i in range(sessions)]
        forward, forward_ref = lstm(values, references, False, "forward_lstm")
        backward, backward_ref = lstm(values, references, True, "backward_lstm")
        context = tf.concat([tf.stack(forward, axis=1), tf.stack(backward, axis=1)], axis=-1)
        context_ref = np.concatenate([np.stack(forward_ref, axis=1), np.stack(backward_ref, axis=1)], axis=-1)
        direct, direct_ref = activate(interest, interest_ref, target, target_ref, "direct_interest")
        contextual, contextual_ref = activate(context, context_ref, target, target_ref, "contextual_interest")
        x = tf.concat([user_profile, target, direct, contextual], axis=1, name="mlp_input")
        x_ref = np.concatenate([users[user_ids], target_ref, direct_ref, contextual_ref], axis=1)
        for index, size in enumerate((64, 32)):
            x, x_ref = linear(x, x_ref, size, "mlp_%d" % index, bias=True)
            x, x_ref = tf.nn.relu(x), np.maximum(x_ref, 0)
        logits, logits_ref = linear(x, x_ref, 1, "logits", bias=True)
        tf.sigmoid(logits, name="prediction")

    groups = [{"concat": name + "/embedding_concat",
               "gathers": [name + "/item_lookup", name + "/category_lookup"]} for name in ("history", "target")]
    metadata = {"model": "synthetic_fixed_batch_dsin", "batch": batch, "seed": seed, "trained": False,
                "sessions": sessions, "session_length": length, "attention_heads": heads, "model_width": width,
                "mlp": [5 * width, 64, 32, 1], "embedding_xla_groups": groups}
    return write_model(directory, graphs, feeds, sigmoid(logits_ref), metadata)
