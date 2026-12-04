"""Implementation of the existing CandidateGenerator protocol."""

from pathlib import Path

from ilpfusion.interfaces import CandidateSpec
from .export import export_pool


class TensorFlowCandidateGenerator:
    def __init__(self, output_dir, config=None):
        self.output_dir = Path(output_dir).resolve()
        self.config = config

    def generate(self, graph):
        pool = export_pool(graph.graph_pb, graph.feeds_npz, graph.outputs,
                           self.output_dir, self.config)
        return tuple(CandidateSpec(
            id=record["id"], kind=record["kind"], covers=tuple(record["covers"]),
            ir=record["ir"], backend=record["backend"],
            artifact=str(self.output_dir / record["artifact"])) for record in pool["candidates"])
