from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ilpfusion.interfaces import CandidateSpec, GraphSpec, ProfileContext, ProfileResult
from ilpfusion.planner import Candidate, Problem, solve


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "toy_problem.json"


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.problem = Problem.load(EXAMPLE)

    def test_global_selection_beats_pattern_first(self):
        result = solve(self.problem, "exhaustive")
        self.assertEqual(set(result["selected_ids"]), {"original_mm", "epilogue"})
        self.assertEqual(result["predicted_cost_us"], 10)
        self.assertEqual(self.problem.check_selection(["mlp", "original_relu"]), 12)

    def test_pattern_excludes_all_overlapping_kinds(self):
        for selected in (["mlp", "epilogue"],
                         ["mlp", "original_mm", "original_relu"]):
            with self.assertRaisesRegex(ValueError, "exclusivity"):
                self.problem.check_selection(selected)

    def test_instruction_overlap_allows_recomputation(self):
        a = Candidate("a", "instruction", ("matmul", "bias"), 2, "hlo", "mock", "mock:a")
        problem = replace(self.problem, candidates=self.problem.candidates + (a,))
        self.assertEqual(problem.check_selection(["a", "epilogue"]), 4)
        self.assertEqual(solve(problem, "exhaustive")["predicted_cost_us"], 4)

    def test_invalid_inputs(self):
        invalid = [replace(self.problem, schema_version=2),
                   replace(self.problem, operators=("matmul", "matmul")),
                   replace(self.problem, candidates=self.problem.candidates[1:])]
        first = self.problem.candidates[0]
        for updates in ({"cost_us": float("nan")}, {"cost_us": -1},
                        {"covers": ("missing",)}, {"covers": ()},
                        {"covers": ("matmul", "matmul")}, {"artifact": ""},
                        {"kind": "unsupported"}):
            invalid.append(replace(self.problem, candidates=(replace(first, **updates),)
                                   + self.problem.candidates[1:]))
        for problem in invalid:
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                problem.validate()
        for selected in ([], ["unknown"], ["mlp", "mlp"]):
            with self.assertRaises(ValueError):
                self.problem.check_selection(selected)

    def test_bidirectional_edges_and_backend_alternatives(self):
        alternative = replace(self.problem.candidates[3], id="mlir_mlp", ir="tf_ir")
        problem = replace(self.problem, candidates=self.problem.candidates + (alternative,))
        problem.validate()
        left, right = problem.adjacency()
        self.assertEqual(left["mlp"], left["mlir_mlp"])
        self.assertIn("mlir_mlp", right["bias"])
        with self.assertRaisesRegex(ValueError, "exclusivity"):
            problem.check_selection(["mlp", "mlir_mlp", "original_relu"])

    def test_cli_exchange(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "selection.json"
            subprocess.run([sys.executable, "-m", "ilpfusion.planner", "--problem",
                            str(EXAMPLE), "--backend", "exhaustive", "--output", str(output)],
                           check=True, cwd=EXAMPLE.parents[2])
            result = json.loads(output.read_text())
            self.assertEqual(result["status"], "optimal")
            self.assertEqual(self.problem.check_selection(result["selected_ids"]),
                             result["predicted_cost_us"])

    @unittest.skipUnless(importlib.util.find_spec("pyscipopt"), "optional SCIP dependency absent")
    def test_scip_matches_reference(self):
        self.assertEqual(solve(self.problem, "scip")["predicted_cost_us"],
                         solve(self.problem, "exhaustive")["predicted_cost_us"])

    def test_mock_generator_profiler_integration(self):
        # Replace these fakes with backend adapters for GPU integration tests.
        class Generator:
            def generate(inner, graph):
                self.assertEqual(graph.outputs, ("relu:0",))
                return [CandidateSpec(**{k: v for k, v in asdict(c).items() if k != "cost_us"})
                        for c in self.problem.candidates]

        class Profiler:
            def profile(inner, artifact, context):
                self.assertEqual(context.cache_policy, "flush_l2")
                cost = next(c.cost_us for c in self.problem.candidates if c.artifact == artifact)
                return ProfileResult(cost, (cost,), "mock:trace", context.signature + artifact)

        context = ProfileContext("mock:graph_digest", "mock:gpu", {"tf": "mock"}, {})
        specs = Generator().generate(GraphSpec("mock:model.pb", "mock:feeds.npz", ("relu:0",)))
        candidates = tuple(Candidate(**asdict(spec), cost_us=Profiler().profile(
            spec.artifact, context).cost_us) for spec in specs)
        self.assertEqual(solve(Problem(self.problem.operators, candidates), "exhaustive")
                         ["predicted_cost_us"], 10)


if __name__ == "__main__":
    unittest.main()
