from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ilpfusion.partition import PartitionProblem, solve_partition
from ilpfusion.planner import Candidate, Problem


def problem_with_cycle():
    operators = ("a1", "a2", "b1", "b2")
    originals = tuple(Candidate("m_" + name, "original", (name,), 10, "GraphDef", "tf_native", name + ".json")
                      for name in operators)
    candidates = originals + (Candidate("a", "instruction", ("a1", "a2"), 1, "GraphDef", "xla_function", "a.json"),
                               Candidate("b", "instruction", ("b1", "b2"), 1, "GraphDef", "xla_function", "b.json"),
                               Candidate("all", "instruction", operators, 3, "GraphDef", "xla_function", "all.json"))
    return PartitionProblem(operators, candidates, (("a1", "a2"), ("b1", "b2"), ("a1", "b2"), ("b1", "a2")),
                            "a" * 64, "b" * 64, "c" * 64)


class PartitionTest(unittest.TestCase):
    def test_exact_partition_excludes_overlapping_instructions(self):
        problem = problem_with_cycle()
        with self.assertRaisesRegex(ValueError, "overlap"):
            problem.selection(["all", "a"])
        with self.assertRaisesRegex(ValueError, "uncovered"):
            problem.selection(["a"])
        with self.assertRaisesRegex(ValueError, "cycle"):
            problem.selection(["a", "b"])
        self.assertEqual(solve_partition(problem, "exhaustive")["selected_ids"], ["all"])

    def test_versions_digests_and_objective_are_checked(self):
        problem = problem_with_cycle()
        solution = solve_partition(problem, "exhaustive")
        self.assertEqual(problem.check_solution(solution), 3)
        for change in ({"problem_sha256": "0" * 64}, {"coverage_mode": "mixed_cover"},
                       {"selected_ids": ["all", "all"]}, {"predicted_cost_us": 1},
                       {"selected_ids": ["a", "b"]}, {"status": "infeasible"},
                       {"objective_bound_us": 4}, {"objective_bound_us": None},
                       {"relative_gap": 0.5}, {"relative_gap": float("nan")}):
            with self.assertRaises(ValueError):
                problem.check_solution({**solution, **change})
        for change in ({"schema_version": 1}, {"coverage_mode": "mixed_cover"},
                       {"dependencies": (("a1", "a2"), ("a2", "a1"))}, {"cost_source": "measured"}):
            with self.assertRaises(ValueError):
                replace(problem, **change).validate()
        for bad_cost in (True, "1", 0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                replace(problem, candidates=(replace(problem.candidates[0], cost_us=bad_cost),)
                        + problem.candidates[1:]).validate()
        # v1 intentionally keeps its research mixed-cover semantics.
        v1 = Problem(problem.operators, problem.candidates)
        self.assertEqual(v1.check_selection(["all", "a"]), 4)

    def test_json_cli_and_finite_time_limit(self):
        problem = problem_with_cycle()
        for limit in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                solve_partition(problem, "exhaustive", limit)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "problem.json").write_text(json.dumps(problem.to_dict()))
            loaded = PartitionProblem.load(root / "problem.json")
            self.assertEqual(loaded.sha256, problem.sha256)
            subprocess.run([sys.executable, "-m", "ilpfusion.partition", "--problem", str(root / "problem.json"),
                            "--output", str(root / "solution.json"), "--backend", "exhaustive"], check=True)
            self.assertEqual(loaded.check_solution(json.loads((root / "solution.json").read_text())), 3)
            (root / "v1.json").write_text(json.dumps({"schema_version": 1}))
            with self.assertRaisesRegex(ValueError, "schema v2"):
                PartitionProblem.load(root / "v1.json")

    @unittest.skipUnless(importlib.util.find_spec("pyscipopt"), "optional SCIP dependency absent")
    def test_scip_adds_cycle_cut_and_matches_exhaustive(self):
        problem = problem_with_cycle()
        solution = solve_partition(problem, "scip")
        self.assertEqual(solution["status"], "optimal")
        self.assertEqual(solution["selected_ids"], ["all"])
        self.assertTrue(solution["cycle_cuts"])
        self.assertEqual(set(solution["cycle_cuts"][0]), {"a", "b"})
        self.assertEqual(solution["predicted_cost_us"], solve_partition(problem, "exhaustive")["predicted_cost_us"])
        self.assertEqual(solution["objective_bound_us"], 3)
        self.assertEqual(solution["relative_gap"], 0)

    @unittest.skipUnless(importlib.util.find_spec("pyscipopt"), "optional SCIP dependency absent")
    def test_deadline_returns_verified_fallback_without_claiming_optimality(self):
        problem = problem_with_cycle()
        solution = solve_partition(problem, "scip", time_limit_s=1e-12)
        self.assertEqual(solution["status"], "fallback")
        self.assertEqual(problem.check_solution(solution), 40)
        self.assertTrue(solution["fallback_reason"])


@unittest.skipUnless(os.environ.get("ILPFUSION_GPU_TESTS") == "1" and os.environ.get("ILPFUSION_SCIP_PYTHON"),
                     "set ILPFUSION_GPU_TESTS and ILPFUSION_SCIP_PYTHON for separate TF/SCIP integration")
class PartitionGPUIntegrationTest(unittest.TestCase):
    def test_three_solver_driven_full_graphs(self):
        from ilpfusion.experiments.run_partition_demo import run_demo

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(os.environ.get("ILPFUSION_PARTITION_OUTPUT", temporary))
            report = run_demo(directory, os.environ["ILPFUSION_SCIP_PYTHON"])
            self.assertTrue(report["passed"], json.dumps(report, indent=2))
            self.assertEqual(len(report["scenarios"]), 3)
            self._check_rejection(directory)

    def _check_rejection(self, directory):
        from ilpfusion.benchmark.runtime import configure_tensorflow
        from ilpfusion.candidates.pool import CandidatePool
        from ilpfusion.materializer.apply import compose

        configure_tensorflow()
        pool = CandidatePool(directory / "pool/pool.json")
        problem = PartitionProblem.load(directory / "pattern_xla/problem.json")
        solution = json.loads((directory / "pattern_xla/solution.json").read_text())
        validation = directory / "validation/validation.json"
        for wrong in ({**solution, "selected_ids": solution["selected_ids"] * 2},
                      {**solution, "problem_sha256": "0" * 64},
                      {**solution, "coverage_mode": "mixed_cover"}):
            with self.assertRaises(ValueError):
                compose(pool, problem, wrong, validation)
        with self.assertRaisesRegex(ValueError, "provenance"):
            compose(pool, replace(problem, validation_sha256="0" * 64),
                    {**solution, "problem_sha256": replace(problem, validation_sha256="0" * 64).sha256}, validation)
        self._check_availability_filter(directory, pool)

    def _check_availability_filter(self, directory, pool):
        from ilpfusion.build_partition import build_problem

        report = json.loads((directory / "validation/validation.json").read_text())
        fused_id = next(record["id"] for record in pool.records.values() if record["kind"] == "pattern")
        for candidate in report["candidates"]:
            if candidate["id"] == fused_id:
                candidate["passed"] = False
        report["passed"] = False
        failed = directory / "failed_pattern_validation.json"
        failed.write_text(json.dumps(report))
        costs = json.loads((directory / "pattern_xla/costs.json").read_text())
        del costs["costs_us"][fused_id]
        cost_path = directory / "filtered_mock_costs.json"
        cost_path.write_text(json.dumps(costs))
        problem = build_problem(directory / "pool/pool.json", failed, cost_path)
        self.assertNotIn(fused_id, {candidate.id for candidate in problem.candidates})
        with self.assertRaisesRegex(ValueError, "exactly"):
            build_problem(directory / "pool/pool.json", failed, directory / "pattern_xla/costs.json")
        original_id = next(record["id"] for record in pool.records.values() if record["kind"] == "original")
        for candidate in report["candidates"]:
            if candidate["id"] == original_id:
                candidate["passed"] = False
        failed.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "all original"):
            build_problem(directory / "pool/pool.json", failed, cost_path)


if __name__ == "__main__":
    unittest.main()
