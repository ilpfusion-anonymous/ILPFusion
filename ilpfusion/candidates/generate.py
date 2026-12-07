"""Deterministic M/N/K enumeration over one specialized GraphDef."""

from dataclasses import asdict, dataclass
from itertools import zip_longest

from ilpfusion.graph.analysis import ELEMENTWISE, digest_json
from ilpfusion.graph.tensors import tensor_name
from ilpfusion.graph.semantics import VIEW_OPS


@dataclass(frozen=True)
class EnumerationConfig:
    max_nodes: int = 8
    max_per_seed: int = 8
    snapshot_sizes: tuple = (2, 4, 8)
    whitelist: tuple = tuple(sorted(ELEMENTWISE))

    def validate(self):
        if type(self.max_nodes) is not int or not 2 <= self.max_nodes <= 64:
            raise ValueError("max_nodes must be between 2 and 64")
        if type(self.max_per_seed) is not int or not 1 <= self.max_per_seed <= 64:
            raise ValueError("max_per_seed must be between 1 and 64")
        if (not self.whitelist or len(set(self.whitelist)) != len(self.whitelist)
                or not set(self.whitelist) <= ELEMENTWISE):
            raise ValueError("K whitelist must be a nonempty subset of supported elementwise ops")
        if (not self.snapshot_sizes or any(type(s) is not int or s < 2 for s in self.snapshot_sizes)
                or len(set(self.snapshot_sizes)) != len(self.snapshot_sizes)):
            raise ValueError("snapshot_sizes must contain unique integer sizes >= 2")


@dataclass(frozen=True)
class CandidateDefinition:
    id: str
    kind: str
    covers: tuple
    live_in: tuple
    live_out: tuple
    ir: str
    backend: str
    implementation_sha256: str
    pattern: str = ""

    def to_dict(self):
        return {**asdict(self), "validation_status": "unvalidated", "selectable": False,
                "cost_us": None}


def _candidate(analysis, kind, covers, pattern=""):
    covers = tuple(name for name in analysis.order if name in covers)
    boundary = analysis.boundary(covers)
    if not boundary.live_out:
        raise ValueError("candidate has no observable output")
    backend = {"original": "tf_native", "pattern": "fused_matmul",
               "instruction": "xla_function"}[kind]
    if kind == "original" and analysis.nodes[covers[0]].op in VIEW_OPS:
        backend = "tf_view"
    identity = {"context_sha256": analysis.context_sha256, "kind": kind, "covers": covers,
                "backend": backend, "pattern": pattern,
                "live_in": [analysis.tensors[name].to_dict() for name in boundary.live_in],
                "live_out": [analysis.tensors[name].to_dict() for name in boundary.live_out],
                "compile": "must_compile_primitive_function_v1" if kind == "instruction" else "native_v1"}
    digest = digest_json(identity)
    prefix = {"original": "m_", "pattern": "n_", "instruction": "k_"}[kind]
    return CandidateDefinition(prefix + digest[:24], kind, covers, boundary.live_in,
                               boundary.live_out, "GraphDef", backend, digest, pattern)


def pattern_candidates(analysis):
    """Match both MatMul+BiasAdd and MatMul+BiasAdd+Relu where legal."""
    result = []
    for bias_name in analysis.operators:
        bias = analysis.nodes[bias_name]
        data_format = bias.attr.get("data_format")
        if bias.op != "BiasAdd" or (data_format is not None and data_format.s != b"NHWC"):
            continue
        mm_name = tensor_name(bias.input[0]).node
        mm = analysis.nodes[mm_name]
        if (mm.op != "MatMul" or any(mm.attr[key].b for key in ("transpose_a", "transpose_b")
                                     if key in mm.attr)):
            continue
        a, w = (analysis.tensors[value] for value in mm.input)
        b = analysis.tensors[bias.input[1]]
        if (len(a.shape) != 2 or len(w.shape) != 2 or len(b.shape) != 1
                or a.shape[1] != w.shape[0] or b.shape[0] != w.shape[1]):
            continue
        pair = {mm_name, bias_name}
        possibilities = [(pair, "MatMul_BiasAdd", bias_name + ":0")]
        for consumer in analysis.consumers[bias_name + ":0"]:
            node = analysis.nodes[consumer]
            if node.op == "Relu":
                possibilities.append((pair | {consumer}, "MatMul_BiasAdd_Relu", consumer + ":0"))
        for covers, pattern, output in possibilities:
            boundary = analysis.boundary(covers)
            # Any fetched/shared intermediate would need an extra output, which
            # _FusedMatMul cannot supply. Terminal outputs may have many users.
            if boundary.live_out != (output,) or not analysis.contraction_is_acyclic(covers):
                continue
            result.append(_candidate(analysis, "pattern", covers, pattern))
    return tuple(result)


def _snapshots(analysis, seed, patterns, config, barriers):
    if seed in barriers:
        return []
    selected, snapshots = {seed}, []

    def remember():
        frozen = frozenset(selected)
        if len(selected) >= 2 and frozen not in snapshots:
            snapshots.append(frozen)

    while len(selected) < config.max_nodes:
        neighbors = {tensor_name(value).node for name in selected for value in analysis.nodes[name].input}
        neighbors = {name for name in neighbors - selected - barriers
                     if analysis.nodes[name].op in config.whitelist}
        if not neighbors:
            break
        # Closest producer first, with topological/name order breaking ties.
        producer = max(neighbors, key=analysis.position.__getitem__)
        if any(any((producer in pattern) != (name in pattern) for name in selected)
               for pattern in patterns):
            remember()
        selected.add(producer)
        if len(selected) in config.snapshot_sizes:
            remember()
    remember()
    return snapshots


def generate_candidates(analysis, config=None):
    config = config or EnumerationConfig()
    config.validate()
    if not analysis.operators:
        raise ValueError("no supported computation nodes remain")
    originals = tuple(_candidate(analysis, "original", {name}) for name in analysis.operators)
    patterns = pattern_candidates(analysis)
    pattern_sets = [set(candidate.covers) for candidate in patterns]
    barriers = set().union(*pattern_sets) if pattern_sets else set()
    instructions, seen = [], set()
    for seed in analysis.operators:
        if analysis.nodes[seed].op not in config.whitelist:
            continue
        unrestricted = _snapshots(analysis, seed, pattern_sets, config, set())
        protected = _snapshots(analysis, seed, pattern_sets, config, barriers)
        accepted = set()
        # Interleave both views so a dense first view does not starve the second.
        for pair in zip_longest(unrestricted, protected):
            for covers in pair:
                if covers is None or covers in accepted or len(accepted) >= config.max_per_seed:
                    continue
                if not analysis.contraction_is_acyclic(covers):
                    continue
                accepted.add(covers)
                if covers not in seen:
                    instructions.append(_candidate(analysis, "instruction", covers))
                    seen.add(covers)
    return originals + patterns + tuple(instructions)
