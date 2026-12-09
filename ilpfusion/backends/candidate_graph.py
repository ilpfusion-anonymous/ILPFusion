"""Build the isolated artifact described by a discovered candidate.

Boundary constants are arguments for all three backends. The caller supplies
their original tensor values; this convention must be retained during profiling
and final materialization. No full-graph replacement is performed here.
"""

from dataclasses import dataclass
import hashlib
from ilpfusion.graph.semantics import host_input_indices

@dataclass
class CandidateGraph:
    graph_def: object
    inputs: dict  # original live-in -> artifact tensor
    outputs: dict  # original live-out -> artifact tensor (including ports)
    execution_nodes: tuple


def build_candidate_graph(analysis, candidate):
    import tensorflow as tf
    from tensorflow.core.framework import function_pb2, graph_pb2
    from .tensorflow_ops import matmul, node, placeholder

    if tuple(candidate.live_in) != analysis.boundary(candidate.covers).live_in or tuple(
            candidate.live_out) != analysis.boundary(candidate.covers).live_out:
        raise ValueError("candidate ABI does not match the source graph")
    graph = graph_pb2.GraphDef()
    graph.versions.ParseFromString(analysis.graph_versions)
    input_map = {}
    reserved = set(analysis.nodes)
    host_values = set()
    if candidate.kind == "original":
        original = analysis.nodes[candidate.covers[0]]
        host_values = {original.input[index] for index in host_input_indices(original)}
    for index, name in enumerate(candidate.live_in):
        generated = "ilpfusion_arg_%d" % index
        while generated in reserved:
            generated += "_"
        reserved.add(generated)
        graph.node.append(placeholder(generated, analysis.tensors[name].shape, analysis.tensors[name].dtype,
                                      "/device:CPU:0" if name in host_values else "/device:GPU:0"))
        input_map[name] = generated + ":0"

    def body_graph():
        body = graph_pb2.GraphDef()
        for name in candidate.covers:
            original = analysis.nodes[name]
            copied = body.node.add()
            copied.CopyFrom(original)
            copied.input[:] = [input_map.get(value, value) for value in original.input]
        return body

    if candidate.kind == "original":
        if len(candidate.covers) != 1:
            raise ValueError("M must contain exactly one node")
        graph.node.extend(body_graph().node)
        output_map = {name: name for name in candidate.live_out}
        execution_nodes = candidate.covers
    elif candidate.kind == "pattern":
        if candidate.pattern not in {"MatMul_BiasAdd", "MatMul_BiasAdd_Relu"}:
            raise ValueError("unsupported pattern")
        mm, bias = (analysis.nodes[name] for name in candidate.covers[:2])
        inputs = [input_map[value] for value in list(mm.input) + [bias.input[1]]]
        fused = matmul(candidate.covers[-1], inputs,
                       "Relu" if candidate.pattern.endswith("_Relu") else "BiasAdd")
        # Preserve all legal MatMul annotations as well as the new epilogue attrs.
        for key, attr in mm.attr.items():
            if key != "_output_shapes":
                fused.attr[key].CopyFrom(attr)
        graph.node.append(fused)
        output_map = {candidate.live_out[0]: fused.name + ":0"}
        execution_nodes = (fused.name,)
    elif candidate.kind == "instruction":
        body = body_graph()

        @tf.function(jit_compile=True, autograph=False)
        def compiled(*arguments):
            values = tf.import_graph_def(
                body, input_map={input_map[name]: value for name, value in zip(candidate.live_in, arguments)},
                return_elements=list(candidate.live_out), name="")
            return tuple(values)

        concrete = compiled.get_concrete_function(
            *[tf.TensorSpec(analysis.tensors[name].shape, tf.dtypes.as_dtype(analysis.tensors[name].dtype))
              for name in candidate.live_in])
        if concrete.graph.as_graph_def().library.function:
            raise ValueError("K backend supports primitive-only bodies")
        function = function_pb2.FunctionDef()
        function.CopyFrom(concrete.function_def)
        function.signature.name = ""
        stable = hashlib.sha256(function.SerializeToString(deterministic=True)).hexdigest()[:24]
        function.signature.name = "ILPFusionCandidate_" + stable
        function.attr["_XlaMustCompile"].b = True
        function.attr["_noinline"].b = True
        graph.library.function.append(function)
        call_name = "ilpfusion_call"
        while call_name in reserved:
            call_name += "_"
        call = node(call_name, function.signature.name, list(input_map.values()))
        call.attr["_XlaMustCompile"].b = True
        graph.node.append(call)
        output_map = {name: "%s:%d" % (call.name, port) for port, name in enumerate(candidate.live_out)}
        execution_nodes = (call.name,)
    else:
        raise ValueError("unknown candidate kind")
    return CandidateGraph(graph, input_map, output_map, execution_nodes)
