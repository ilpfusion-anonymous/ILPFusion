"""Backend extension contracts, not implementations of TensorFlow passes.

Paths and tensor names must be stable across compiler export/import. Candidate
artifacts must retain tensor ports, control edges, attrs, functions, provenance
and a legal materialization recipe; coverage alone is insufficient to rewrite.
"""

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

from .planner import Problem


@dataclass(frozen=True)
class GraphSpec:
    graph_pb: str  # frozen binary GraphDef with variables converted to constants
    feeds_npz: str  # keys are full tensor names, e.g. input:0
    outputs: tuple  # full tensor names including output ports


@dataclass(frozen=True)
class RunConfig:
    warmup: int = 20
    iterations: int = 100
    compiler: str = "tensorflow"  # tensorflow | xla | base (future adapter)
    trace_dir: str = "artifacts/trace"


@dataclass(frozen=True)
class RunResult:
    wall_time_us: float
    gpu_time_us: float  # device measurement; never substitute wall time
    trace_path: str
    outputs_npz: str


@dataclass(frozen=True)
class ProfileContext:
    # Include graph/constant/input-value digest in signature as appropriate.
    signature: str
    gpu: str
    software_versions: Mapping[str, str]
    input_metadata: Mapping[str, object]  # shapes, dtype, layout, values/digest
    warmup: int = 20
    iterations: int = 100
    cache_policy: str = "flush_l2"


@dataclass(frozen=True)
class ProfileResult:
    cost_us: float
    samples_us: tuple
    trace_path: str
    cache_key: str


@dataclass(frozen=True)
class CandidateSpec:
    id: str
    kind: str
    covers: tuple
    ir: str
    backend: str
    artifact: str


class GraphRunner(Protocol):
    def freeze(self, saved_model: str, signature: str, output_pb: str) -> GraphSpec:
        """Export inference graph; adapter supplies feeds and output names."""
        ...

    def run(self, graph: GraphSpec, config: RunConfig) -> RunResult:
        """Synchronize outputs, warm up, measure, and export TF Profiler trace."""
        ...


class CandidateGenerator(Protocol):
    def generate(self, graph: GraphSpec) -> Sequence[CandidateSpec]:
        """Enumerate without mutating source; attach measured costs after profiling."""
        ...


class CandidateProfiler(Protocol):
    def profile(self, artifact: str, context: ProfileContext) -> ProfileResult:
        """Compile and benchmark the actual original/pattern/instruction artifact."""
        ...


class GraphMaterializer(Protocol):
    def apply(self, graph: GraphSpec, problem: Problem, selected_ids: Sequence[str],
              output_pb: str) -> GraphSpec:
        """Validate selection, backend support, boundaries and DAG, then rewrite.

        Instruction overlap requires explicit recomputation and output ownership.
        Validate numeric equivalence before returning the new frozen graph.
        """
        ...
