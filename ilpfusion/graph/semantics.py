"""Small explicit dtype/memory contract for static recommendation inference."""

DATA_DTYPES = {"float32", "int32", "int64"}
STRUCTURAL = frozenset({"GatherV2", "Pack", "Reshape", "ConcatV2", "BatchMatMulV2", "Mean", "Softmax", "Split",
                        "Sum", "Transpose"})
VIEW_OPS = frozenset({"Reshape"})


def host_input_indices(node):
    if node.op in {"GatherV2", "ConcatV2"}:
        return {len(node.input) - 1}
    if node.op in {"Reshape", "Mean", "Sum", "Transpose"}:
        return {1}
    if node.op == "Split":
        return {0}
    return set()


def validate_structural(node, nodes):
    """Axes and shapes must be frozen Consts, not arbitrary runtime programs."""
    from .tensors import tensor_name

    for index in host_input_indices(node):
        source = nodes[tensor_name(node.input[index]).node]
        if source.op != "Const" or source.attr["dtype"].type not in {3, 9}:  # DT_INT32 / DT_INT64
            raise ValueError("axis/shape must be a static integer Const: " + node.name)
    if node.op == "GatherV2" and "batch_dims" in node.attr and node.attr["batch_dims"].i != 0:
        raise ValueError("only GatherV2 batch_dims=0 is supported")
