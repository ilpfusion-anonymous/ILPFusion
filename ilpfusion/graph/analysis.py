"""Static FP32 inference with integer indices/metadata for recommendation graphs.

Feeds are Placeholder:0 only. Consts are supply nodes, not billed operators.
Identity/IdentityN are aliases removed before enumeration. Axis/shape operands
are frozen integer Consts; int32/int64 feeds are supported. Other unsupported
reachable ops, control edges, colocation and distributed placement are rejected.
TensorFlow is imported lazily; constructing an analysis performs no execution.
"""

from dataclasses import dataclass
import hashlib
import heapq
import json

from .tensors import tensor_name
from .semantics import DATA_DTYPES, STRUCTURAL, validate_structural


ELEMENTWISE = frozenset({"BiasAdd", "Add", "AddV2", "Sub", "Mul", "Relu", "Rsqrt", "Sigmoid", "Tanh"})
COMPUTE = ELEMENTWISE | {"MatMul"} | STRUCTURAL
SUPPLY = frozenset({"Placeholder", "Const"})
ALIASES = frozenset({"Identity", "IdentityN"})


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def graph_digest(graph_def):
    return hashlib.sha256(graph_def.SerializeToString(deterministic=True)).hexdigest()


def topological_order(nodes):
    """Stable Kahn traversal; all inputs must be data edges into this node set."""
    dependencies = {name: {tensor_name(value).node for value in node.input}
                    for name, node in nodes.items()}
    if any(not parents <= nodes.keys() for parents in dependencies.values()):
        raise ValueError("missing graph producer")
    consumers = {name: set() for name in nodes}
    for name, parents in dependencies.items():
        for parent in parents:
            consumers[parent].add(name)
    ready = [name for name, parents in dependencies.items() if not parents]
    heapq.heapify(ready)
    result = []
    while ready:
        name = heapq.heappop(ready)
        result.append(name)
        for consumer in sorted(consumers[name]):
            dependencies[consumer].remove(name)
            if not dependencies[consumer]:
                heapq.heappush(ready, consumer)
    if len(result) != len(nodes):
        raise ValueError("graph contains a data dependency cycle")
    return tuple(result)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple
    dtype: str

    def to_dict(self):
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype}


@dataclass(frozen=True)
class Boundary:
    live_in: tuple
    live_out: tuple


class GraphAnalysis:
    def __init__(self, source, feeds, fetches):
        import tensorflow as tf
        from tensorflow.core.framework import graph_pb2

        # Every mutation below targets protobuf copies, including shape specialization.
        self.source_sha256 = graph_digest(source)
        self.feed_specs = self._feed_specs(feeds)
        if not fetches or len(set(fetches)) != len(fetches):
            raise ValueError("fetches must be nonempty and unique")
        self.fetches = tuple(str(tensor_name(value, explicit=True)) for value in fetches)
        all_nodes = {}
        for node in source.node:
            if node.name in all_nodes:
                raise ValueError("duplicate node name: " + node.name)
            all_nodes[node.name] = node
        reachable = set()
        pending = [tensor_name(name).node for name in self.fetches]
        while pending:
            name = pending.pop()
            if name in reachable:
                continue
            if name not in all_nodes:
                raise ValueError("missing producer or fetch: " + name)
            node = all_nodes[name]
            if any(value.startswith("^") for value in node.input):
                raise ValueError("control edges are unsupported: " + name)
            reachable.add(name)
            pending.extend(tensor_name(value).node for value in node.input)
        retained = {name: all_nodes[name] for name in reachable}
        order = topological_order(retained)
        graph = graph_pb2.GraphDef()
        graph.versions.CopyFrom(source.versions)
        for name in order:
            original = retained[name]
            if original.op not in COMPUTE | SUPPLY | ALIASES:
                raise ValueError("unsupported reachable op %s: %s" % (original.op, name))
            if "_class" in original.attr or any(attr.startswith("_Xla") for attr in original.attr):
                raise ValueError("colocation/precompiled placement is unsupported: " + name)
            if original.device:
                device = tf.DeviceSpec.from_string(original.device)
                if (device.job is not None or device.replica is not None or device.task is not None
                        or device.device_type != "GPU" or device.device_index != 0):
                    raise ValueError("only local GPU:0 placement is supported: " + name)
            node = graph.node.add()
            node.CopyFrom(original)
            node.device = "/device:GPU:0"
            if node.op == "Placeholder":
                key = name + ":0"
                if key not in self.feed_specs:
                    raise ValueError("missing Placeholder feed: " + key)
                spec = self.feed_specs[key]
                declared = tf.TensorShape(node.attr["shape"].shape)
                if not declared.is_compatible_with(spec["shape"]):
                    raise ValueError("feed shape conflicts with Placeholder: " + key)
                if tf.dtypes.as_dtype(node.attr["dtype"].type).name != spec["dtype"]:
                    raise ValueError("feed dtype conflicts with Placeholder: " + key)
                node.attr["shape"].shape.CopyFrom(tf.TensorShape(spec["shape"]).as_proto())
        required = {n.name + ":0" for n in graph.node if n.op == "Placeholder"}
        if required != self.feed_specs.keys():
            raise ValueError("feeds must match the reachable Placeholder:0 tensors exactly")
        # Import before alias removal validates all ports/types, even IdentityN's
        # multiple results and stale/invalid Identity attributes.
        imported = self._import(graph, tf)
        for name in self.fetches:
            try:
                imported.get_tensor_by_name(name)
            except (KeyError, ValueError) as exc:
                raise ValueError("invalid fetch tensor: " + name) from exc
        self.aliases = {}
        normalized = graph_pb2.GraphDef()
        normalized.versions.CopyFrom(graph.versions)
        for original in graph.node:
            inputs = [self.aliases.get(str(tensor_name(value)), str(tensor_name(value)))
                      for value in original.input]
            if original.op in ALIASES:
                for port, value in enumerate(inputs):
                    self.aliases["%s:%d" % (original.name, port)] = value
                continue
            node = normalized.node.add()
            node.CopyFrom(original)
            node.input[:] = inputs
        self.fetch_map = {name: self.aliases.get(name, name) for name in self.fetches}
        # IdentityN can make one dependency branch redundant. Prune that branch
        # after alias resolution, keeping supplied Placeholders as the feed ABI.
        by_name = {node.name: node for node in normalized.node}
        needed, pending = set(), [tensor_name(value).node for value in self.fetch_map.values()]
        while pending:
            name = pending.pop()
            if name not in needed:
                needed.add(name)
                pending.extend(tensor_name(value).node for value in by_name[name].input)
        needed.update(name for name, node in by_name.items() if node.op == "Placeholder")
        unused = set(by_name) - needed
        kept = [node for node in normalized.node if node.name in needed]
        del normalized.node[:]
        normalized.node.extend(kept)
        tf_graph = self._import(normalized, tf)
        self._graph_bytes = normalized.SerializeToString(deterministic=True)
        self.graph_versions = normalized.versions.SerializeToString()
        self.normalized_sha256 = hashlib.sha256(self._graph_bytes).hexdigest()
        # NodeDefs are copies of source. Return a further copy in graph_def().
        self.nodes = {node.name: node for node in normalized.node}
        for node in normalized.node:
            if node.op in STRUCTURAL:
                validate_structural(node, self.nodes)
        self.order = tuple(self.nodes)
        self.position = {name: index for index, name in enumerate(self.order)}
        self.operators = tuple(name for name in self.order if self.nodes[name].op in COMPUTE)
        self.pruned_nodes = tuple(sorted((set(all_nodes) - reachable) | unused))
        self.tensors = {}
        self.consumers = {}
        self.outputs = {}
        for operation in tf_graph.get_operations():
            names = []
            for output in operation.outputs:
                if output.dtype.name not in DATA_DTYPES or not output.shape.is_fully_defined():
                    raise ValueError("all tensors must have static float32/int32/int64 types/shapes: " + output.name)
                if operation.type in COMPUTE and output.dtype != tf.float32:
                    raise ValueError("computation payload must remain FP32: " + output.name)
                shape = tuple(output.shape.as_list())
                if any(dimension <= 0 for dimension in shape):
                    raise ValueError("zero-sized tensors are unsupported: " + output.name)
                self.tensors[output.name] = TensorInfo(output.name, shape, output.dtype.name)
                self.consumers[output.name] = tuple(sorted({op.name for op in output.consumers()},
                                                         key=self.position.__getitem__))
                names.append(output.name)
            self.outputs[operation.name] = tuple(names)
        self.context_sha256 = digest_json({"graph": self.normalized_sha256,
                                           "feeds": self.feed_specs, "fetches": self.fetch_map,
                                           "normalization": "identity_alias_v1",
                                           "constant_binding": "boundary_arguments"})

    @staticmethod
    def _import(graph_def, tf):
        graph = tf.Graph()
        try:
            with graph.as_default():
                tf.import_graph_def(graph_def, name="")
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid GraphDef: " + str(exc)) from exc
        return graph

    @staticmethod
    def _feed_specs(feeds):
        if not isinstance(feeds, dict) or not feeds:
            raise ValueError("feed shape/dtype mapping is required")
        result = {}
        for name, spec in feeds.items():
            tensor = tensor_name(name, explicit=True)
            if tensor.port != 0 or spec.get("dtype") not in DATA_DTYPES:
                raise ValueError("only float32/int32/int64 Placeholder:0 feeds are supported: " + name)
            shape = spec.get("shape")
            if not isinstance(shape, (tuple, list)) or any(type(d) is not int or d <= 0 for d in shape):
                raise ValueError("feeds require static positive dimensions: " + name)
            result[name] = {"shape": list(shape), "dtype": spec["dtype"]}
        return result

    def graph_def(self):
        from tensorflow.core.framework import graph_pb2

        return graph_pb2.GraphDef.FromString(self._graph_bytes)

    def boundary(self, covers):
        covered = set(covers)
        if not covered or not covered <= set(self.operators):
            raise ValueError("candidate must cover supported computation nodes")
        live_in, live_out = [], []
        for name in self.order:
            if name not in covered:
                continue
            for value in self.nodes[name].input:
                if tensor_name(value).node not in covered and value not in live_in:
                    live_in.append(value)
            for output in self.outputs[name]:
                if (output in self.fetch_map.values()
                        or any(consumer not in covered for consumer in self.consumers[output])):
                    live_out.append(output)
        return Boundary(tuple(live_in), tuple(live_out))

    def contraction_is_acyclic(self, covers):
        """Check one proposed unit plus singleton remaining computation units."""
        covered = set(covers)
        if not covered or not covered <= set(self.operators):
            raise ValueError("invalid contraction")
        owners = {name: "candidate" if name in covered else "singleton:" + name
                  for name in self.operators}
        return self.quotient_order(owners) is not None

    def quotient_order(self, owners):
        """Return unit order or None for a cycle; reusable by partition planning."""
        if owners.keys() != set(self.operators):
            raise ValueError("each computation node needs an owner")
        dependencies = {owner: set() for owner in owners.values()}
        for name in self.operators:
            target = owners[name]
            for value in self.nodes[name].input:
                producer = tensor_name(value).node
                if producer in owners and owners[producer] != target:
                    dependencies[target].add(owners[producer])
        order = []
        while dependencies:
            ready = sorted(name for name, parents in dependencies.items() if not parents)
            if not ready:
                return None
            for name in ready:
                del dependencies[name]
            for parents in dependencies.values():
                parents.difference_update(ready)
            order.extend(ready)
        return tuple(order)

    def to_dict(self):
        return {"source_graph_sha256": self.source_sha256,
                "normalized_graph_sha256": self.normalized_sha256,
                "context_sha256": self.context_sha256, "feeds": self.feed_specs,
                "fetch_map": self.fetch_map, "aliases": self.aliases,
                "pruned_nodes": list(self.pruned_nodes), "operators": list(self.operators),
                "normalization": "identity_alias_v1", "constant_binding": "boundary_arguments",
                "tensors": [self.tensors[name].to_dict() for name in sorted(self.tensors)],
                "edges": [{"tensor": value, "consumer": name, "input_port": port}
                          for name in self.order for port, value in enumerate(self.nodes[name].input)]}
