"""Probe the proposed backends; this is not a candidate generator or benchmark.

Run with installed TF 2.12 from outside the TensorFlow source directory:
  docker exec -i -w /tmp tf212-build python3 - \
    < ilpfusion/experiments/validate_mvp_backends.py
"""

import json

import numpy as np
import tensorflow as tf
from tensorflow.core.framework import graph_pb2, node_def_pb2
from tensorflow.core.protobuf import rewriter_config_pb2


def node(name, op, inputs=()):
    result = node_def_pb2.NodeDef(name=name, op=op, input=inputs)
    result.device = "/device:GPU:0"
    return result


def build(mode, relu=False):
    graph = graph_pb2.GraphDef()
    for name, shape in (("x", [4, 16]), ("w", [16, 8]),
                        ("b", [8]), ("scale", [4, 8])):
        n = node(name, "Placeholder")
        n.attr["dtype"].type = tf.float32.as_datatype_enum
        n.attr["shape"].shape.CopyFrom(tf.TensorShape(shape).as_proto())
        graph.node.append(n)

    fused = mode == "pattern"
    mm = node("mm", "_FusedMatMul" if fused else "MatMul",
              ["x", "w", "b"] if fused else ["x", "w"])
    mm.attr["T"].type = tf.float32.as_datatype_enum
    mm.attr["transpose_a"].b = False
    mm.attr["transpose_b"].b = False
    if fused:
        mm.attr["num_args"].i = 1
        mm.attr["fused_ops"].list.s.extend(
            [b"BiasAdd", b"Relu"] if relu else [b"BiasAdd"])
        mm.attr["epsilon"].f = 0.0001
        mm.attr["leakyrelu_alpha"].f = 0.2
    graph.node.append(mm)

    if mode == "xla":
        @tf.function(jit_compile=True, autograph=False)
        def epilogue(value, bias, scale):
            return tf.math.sigmoid(tf.nn.bias_add(value, bias)) * scale

        concrete = epilogue.get_concrete_function(
            tf.TensorSpec([4, 8], tf.float32),
            tf.TensorSpec([8], tf.float32),
            tf.TensorSpec([4, 8], tf.float32))
        fdef = concrete.function_def
        fdef.signature.name = "ILPFusionEpilogue"
        fdef.attr["_XlaMustCompile"].b = True
        fdef.attr["_noinline"].b = True
        graph.library.function.append(fdef)
        call = node("out", fdef.signature.name, ["mm", "b", "scale"])
        call.attr["_XlaMustCompile"].b = True
        graph.node.append(call)
    else:
        value = "mm"
        if not fused:
            bias = node("bias", "BiasAdd", [value, "b"])
            bias.attr["T"].type = tf.float32.as_datatype_enum
            bias.attr["data_format"].s = b"NHWC"
            graph.node.append(bias)
            value = "bias"
        if relu:
            out = node("out", "Identity" if fused else "Relu", [value])
            out.attr["T"].type = tf.float32.as_datatype_enum
            graph.node.append(out)
        else:
            sigmoid = node("sigmoid", "Sigmoid", [value])
            sigmoid.attr["T"].type = tf.float32.as_datatype_enum
            out = node("out", "Mul", ["sigmoid", "scale"])
            out.attr["T"].type = tf.float32.as_datatype_enum
            graph.node.extend([sigmoid, out])
    # A frozen GraphDef must carry its FunctionDef library through serialization.
    return graph_pb2.GraphDef.FromString(graph.SerializeToString())


def run(graph_def, feeds):
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(graph_def, name="")
    config = tf.compat.v1.ConfigProto(allow_soft_placement=False)
    config.graph_options.optimizer_options.opt_level = tf.compat.v1.OptimizerOptions.L0
    config.graph_options.optimizer_options.global_jit_level = tf.compat.v1.OptimizerOptions.OFF
    config.graph_options.rewrite_options.disable_meta_optimizer = True
    config.graph_options.rewrite_options.remapping = rewriter_config_pb2.RewriterConfig.OFF
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        return session.run("out:0", feed_dict={name + ":0": value
                                              for name, value in feeds.items()})


def main():
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("This probe requires a CUDA GPU")
    tf.config.experimental.enable_tensor_float_32_execution(False)
    rng = np.random.default_rng(123)
    feeds = {name: rng.normal(0, 0.1, shape).astype(np.float32)
             for name, shape in (("x", (4, 16)), ("w", (16, 8)),
                                 ("b", (8,)), ("scale", (4, 8)))}
    differences = {}
    for relu, modes in ((False, ("pattern", "xla")), (True, ("pattern",))):
        reference = run(build("original", relu), feeds)
        for mode in modes:
            actual = run(build(mode, relu), feeds)
            np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-4)
            differences[mode + ("_relu" if relu else "_bias")] = float(
                np.max(np.abs(actual - reference)))
    print(json.dumps({"tf_version": tf.__version__, "max_abs_diff": differences}, indent=2))


if __name__ == "__main__":
    main()
