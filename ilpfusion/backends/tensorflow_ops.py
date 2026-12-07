"""Small GraphDef construction helpers for the execution-path milestone.

These helpers construct explicit artifacts. They do not discover candidates or
decide whether a pattern replacement is legal in an arbitrary input graph.
"""

import hashlib

import tensorflow as tf
from tensorflow.core.framework import function_pb2, node_def_pb2


def node(name, op, inputs=()):
    result = node_def_pb2.NodeDef(name=name, op=op, input=inputs)
    result.device = "/device:GPU:0"
    return result


def float_op(name, op, inputs):
    result = node(name, op, inputs)
    result.attr["T"].type = tf.float32.as_datatype_enum
    return result


def placeholder(name, shape, dtype=tf.float32, device="/device:GPU:0"):
    result = node(name, "Placeholder")
    result.device = device
    result.attr["dtype"].type = tf.dtypes.as_dtype(dtype).as_datatype_enum
    result.attr["shape"].shape.CopyFrom(tf.TensorShape(shape).as_proto())
    return result


def matmul(name, inputs, activation=None):
    """Build FP32 MatMul or the two supported cuBLASLt epilogues."""
    if activation not in (None, "BiasAdd", "Relu"):
        raise ValueError("only BiasAdd and BiasAdd+Relu epilogues are supported")
    if len(inputs) != (2 if activation is None else 3):
        raise ValueError("incorrect MatMul input count")
    result = float_op(name, "MatMul" if activation is None else "_FusedMatMul", inputs)
    result.attr["transpose_a"].b = False
    result.attr["transpose_b"].b = False
    if activation is not None:
        result.attr["num_args"].i = 1
        result.attr["fused_ops"].list.s.extend(
            [b"BiasAdd", b"Relu"] if activation == "Relu" else [b"BiasAdd"])
        result.attr["epsilon"].f = 1e-4
        result.attr["leakyrelu_alpha"].f = 0.2
    return result


def xla_epilogue(graph_def, name, inputs, shapes, include_bias):
    """Append a primitive-only must-compile FunctionDef and a direct call.

    Static inputs are explicit function arguments, including bias; no captured
    constants or process-local function registrations are needed at reload.
    """
    expected = 3 if include_bias else 2
    if len(inputs) != expected or len(shapes) != expected:
        raise ValueError("incorrect epilogue ABI")

    @tf.function(jit_compile=True, autograph=False)
    def epilogue(*args):
        value = tf.nn.bias_add(args[0], args[1]) if include_bias else args[0]
        return tf.math.sigmoid(value) * args[-1]

    concrete = epilogue.get_concrete_function(
        *[tf.TensorSpec(shape, tf.float32) for shape in shapes])
    if concrete.graph.as_graph_def().library.function:
        raise ValueError("this backend supports primitive-only function bodies")
    function = function_pb2.FunctionDef()
    function.CopyFrom(concrete.function_def)
    function.signature.name = ""
    digest = hashlib.sha256(function.SerializeToString(deterministic=True)).hexdigest()[:16]
    function.signature.name = "ILPFusionEpilogue_" + digest
    function.attr["_XlaMustCompile"].b = True
    function.attr["_noinline"].b = True
    if any(f.signature.name == function.signature.name for f in graph_def.library.function):
        raise ValueError("duplicate generated function name")
    graph_def.library.function.append(function)
    call = node(name, function.signature.name, inputs)
    call.attr["_XlaMustCompile"].b = True
    graph_def.node.append(call)
    return function.signature.name
