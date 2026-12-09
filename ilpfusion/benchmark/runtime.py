"""Strict GPU runner shared by manual artifacts and later profiling work."""

import os


AUTO_JIT_MODES = frozenset({"base_compiler", "ilpfusion_post_xla"})


def configure_tensorflow(mode="ilpfusion"):
    # Call before importing TensorFlow: TF_XLA_FLAGS is parsed during startup.
    if mode not in AUTO_JIT_MODES | {"ilpfusion", "unfused"}:
        raise ValueError("unknown execution mode")
    auto_jit = mode in AUTO_JIT_MODES
    os.environ["TF_XLA_FLAGS"] = ("--tf_xla_auto_jit=2 --tf_xla_min_cluster_size=2"
                                 if auto_jit else "--tf_xla_auto_jit=0")
    import tensorflow as tf

    if not tf.__version__.startswith("2.12."):
        raise RuntimeError("this execution backend requires TensorFlow 2.12.x")
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("a CUDA GPU is required; CPU fallback is disabled")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    tf.config.optimizer.set_jit(auto_jit)
    return tf


def session_config(tf, mode="ilpfusion"):
    from tensorflow.core.protobuf import rewriter_config_pb2

    config = tf.compat.v1.ConfigProto(allow_soft_placement=False)
    config.gpu_options.allow_growth = True
    if mode in AUTO_JIT_MODES:
        config.graph_options.optimizer_options.opt_level = tf.compat.v1.OptimizerOptions.L1
        config.graph_options.optimizer_options.global_jit_level = tf.compat.v1.OptimizerOptions.ON_2
        config.graph_options.rewrite_options.remapping = rewriter_config_pb2.RewriterConfig.ON
        config.graph_options.rewrite_options.min_graph_nodes = -1
        return config
    config.graph_options.optimizer_options.opt_level = tf.compat.v1.OptimizerOptions.L0
    config.graph_options.optimizer_options.global_jit_level = tf.compat.v1.OptimizerOptions.OFF
    config.graph_options.rewrite_options.disable_meta_optimizer = True
    config.graph_options.rewrite_options.remapping = rewriter_config_pb2.RewriterConfig.OFF
    config.graph_options.rewrite_options.function_optimization = rewriter_config_pb2.RewriterConfig.OFF
    return config
