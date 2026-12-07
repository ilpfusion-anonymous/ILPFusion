"""Schema v2 exact-partition planner. The paper's v1 mixed cover is unchanged.

This module has no TensorFlow dependency and can run in a separate SCIP venv.
Each cyclic incumbent adds a no-good cut over its actual quotient cycle.
"""

import argparse
from dataclasses import asdict, dataclass, replace
import itertools
import json
import math
from pathlib import Path
import re
import sys
import time

from .graph.analysis import digest_json
from .planner import Candidate, Problem


def cycle_in(edges, vertices):
    adjacency = {vertex: set() for vertex in vertices}
    for producer, consumer in edges:
        adjacency[producer].add(consumer)
    # Iterative DFS avoids recursion limits on large DAGs.
    done = set()
    for root in sorted(adjacency):
        if root in done:
            continue
        path, active = [root], {root: 0}
        stack = [iter(sorted(adjacency[root]))]
        while stack:
            child = next(stack[-1], None)
            if child is None:
                finished = path.pop()
                done.add(finished)
                active.pop(finished)
                stack.pop()
            elif child in active:
                return tuple(path[active[child]:])
            elif child not in done:
                active[child] = len(path)
                path.append(child)
                stack.append(iter(sorted(adjacency[child])))
    return ()


@dataclass(frozen=True)
class PartitionProblem:
    operators: tuple
    candidates: tuple
    dependencies: tuple
    pool_sha256: str
    context_sha256: str
    validation_sha256: str
    cost_source: str = "mock"
    schema_version: int = 2
    coverage_mode: str = "partition"
    profile_evidence: dict = None

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if data.get("schema_version") != 2 or data.get("coverage_mode") != "partition":
            raise ValueError("expected schema v2 with partition coverage")
        data["operators"] = tuple(data["operators"])
        data["dependencies"] = tuple(tuple(edge) for edge in data["dependencies"])
        data["candidates"] = tuple(Candidate(**{**c, "covers": tuple(c["covers"])}) for c in data["candidates"])
        result = cls(**data)
        result.validate()
        return result

    def to_dict(self):
        data = asdict(self)
        if self.profile_evidence is None:
            data.pop("profile_evidence")  # Preserve existing mock v2 problem digests.
        return data

    @property
    def sha256(self):
        return digest_json(self.to_dict())

    def validate(self):
        if self.schema_version != 2 or self.coverage_mode != "partition":
            raise ValueError("expected schema v2 with partition coverage")
        if any(type(candidate.cost_us) not in (int, float) or not math.isfinite(candidate.cost_us)
               or candidate.cost_us < 0 or (candidate.cost_us == 0 and not
                   (candidate.kind == "original" and candidate.backend == "tf_view")) for candidate in self.candidates):
            raise ValueError("costs must be finite positive numbers, except verified original views")
        if not math.isfinite(sum(candidate.cost_us for candidate in self.candidates)):
            raise ValueError("total candidate costs overflow")
        # Reuse the common candidate/unique-original checks, not v1 coverage.
        Problem(self.operators, tuple(replace(c, cost_us=1.0) if c.cost_us == 0 else c
                                      for c in self.candidates)).validate()
        if self.cost_source == "mock":
            if self.profile_evidence is not None:
                raise ValueError("mock costs cannot claim GPU evidence")
        elif self.cost_source == "nsys_gpu":
            evidence = self.profile_evidence
            if (not isinstance(evidence, dict) or evidence.get("metric") != "median_gpu_kernel_sum_us"
                    or evidence.get("cache_policy") not in {"hot", "flush_l2"}
                    or any(not isinstance(evidence.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", evidence[key])
                           for key in ("costs_sha256", "profile_context_sha256"))):
                raise ValueError("real GPU costs require valid profiling evidence")
        else:
            raise ValueError("unknown cost source")
        for digest in (self.pool_sha256, self.context_sha256, self.validation_sha256):
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("invalid provenance digest")
        if (any(len(edge) != 2 or not set(edge) <= set(self.operators) for edge in self.dependencies)
                or len(set(self.dependencies)) != len(self.dependencies)):
            raise ValueError("invalid or duplicate operator dependencies")
        if cycle_in(self.dependencies, self.operators):
            raise ValueError("original computation graph must be acyclic")

    def selection(self, selected, allow_cycles=False):
        self.validate()
        selected = tuple(selected)
        by_id = {candidate.id: candidate for candidate in self.candidates}
        if len(set(selected)) != len(selected) or not set(selected) <= by_id.keys():
            raise ValueError("unknown or duplicate selected IDs")
        owners = {}
        for identifier in selected:
            for operator in by_id[identifier].covers:
                if operator in owners:
                    raise ValueError("partition overlap: " + operator)
                owners[operator] = identifier
        if owners.keys() != set(self.operators):
            raise ValueError("partition leaves uncovered operators")
        edges = {(owners[a], owners[b]) for a, b in self.dependencies if owners[a] != owners[b]}
        cycle = cycle_in(edges, selected)
        if cycle and not allow_cycles:
            raise ValueError("selected units create a quotient cycle")
        return sum(by_id[identifier].cost_us for identifier in selected), cycle

    def check_solution(self, solution):
        if (solution.get("schema_version") != 2 or solution.get("coverage_mode") != "partition"
                or solution.get("problem_sha256") != self.sha256
                or solution.get("pool_sha256") != self.pool_sha256
                or solution.get("cost_source") != self.cost_source):
            raise ValueError("solution mode/provenance mismatch")
        if solution.get("status") not in {"optimal", "timelimit", "gaplimit", "fallback"}:
            raise ValueError("solution has no supported incumbent status")
        cost, _ = self.selection(solution["selected_ids"])
        reported = solution.get("predicted_cost_us")
        if (not isinstance(reported, (int, float)) or not math.isfinite(reported)
                or not math.isclose(cost, reported, rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("solution objective mismatch")
        bound, gap = solution.get("objective_bound_us"), solution.get("relative_gap")
        if bound is not None:
            if type(bound) not in (int, float) or not math.isfinite(bound) or bound < 0 or bound > cost + 1e-8:
                raise ValueError("invalid solution objective bound")
            expected_gap = max(0.0, cost - bound) / max(abs(cost), 1e-12)
            if type(gap) not in (int, float) or not math.isfinite(gap) or not math.isclose(gap, expected_gap, abs_tol=1e-9):
                raise ValueError("invalid solution gap")
        elif gap is not None:
            raise ValueError("solution gap needs a valid bound")
        if solution["status"] == "optimal" and (bound is None or not math.isclose(bound, cost, abs_tol=1e-9) or gap != 0):
            raise ValueError("optimal solution needs a matching bound and zero gap")
        return cost


def solve_partition(problem, backend="scip", time_limit_s=60.0):
    problem.validate()
    if not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("time_limit_s must be finite and positive")
    start = time.monotonic()
    solver_environment = {"python": sys.executable}
    cuts, bound, reason = [], None, None
    selected = [c.id for c in problem.candidates if c.kind == "original"]
    cost, _ = problem.selection(selected)
    status = "fallback"
    if backend == "exhaustive":
        if len(problem.candidates) > 20:
            raise ValueError("exhaustive backend is limited to 20 candidates")
        complete = True
        for bits in itertools.product((0, 1), repeat=len(problem.candidates)):
            if time.monotonic() - start >= time_limit_s:
                complete = False
                break
            ids = [c.id for c, bit in zip(problem.candidates, bits) if bit]
            try:
                candidate_cost, _ = problem.selection(ids)
            except ValueError:
                continue
            if candidate_cost < cost:
                cost, selected = candidate_cost, ids
        status = "optimal" if complete else "timelimit"
        bound = cost if complete else 0.0
    elif backend == "scip":
        try:
            import pyscipopt
            from pyscipopt import Model, quicksum
        except ImportError as exc:
            raise RuntimeError("SCIP requires pyscipopt in the selected Python environment") from exc
        solver_environment["pyscipopt_version"] = pyscipopt.__version__
        model = Model("ILPFusionPartition")
        model.hideOutput()
        variables = {candidate.id: model.addVar(name="c%d" % i, vtype="B")
                     for i, candidate in enumerate(problem.candidates)}
        model.setObjective(quicksum(c.cost_us * variables[c.id] for c in problem.candidates), "minimize")
        for operator in problem.operators:
            model.addCons(quicksum(variables[c.id] for c in problem.candidates if operator in c.covers) == 1)
        while True:
            remaining = time_limit_s - (time.monotonic() - start)
            if remaining <= 0:
                reason = "time limit before an acyclic SCIP incumbent; using original units"
                break
            model.setRealParam("limits/time", remaining)
            model.optimize()
            solver_status = str(model.getStatus())
            candidate_bound = float(model.getDualbound())
            if math.isfinite(candidate_bound) and abs(candidate_bound) < 1e19:
                bound = max(bound or 0.0, candidate_bound)
            if model.getNSols() == 0:
                reason = "SCIP returned no incumbent; using original units"
                break
            ids = [c.id for c in problem.candidates if model.getVal(variables[c.id]) > 0.5]
            candidate_cost, cycle = problem.selection(ids, allow_cycles=True)
            if not cycle:
                selected, cost = ids, candidate_cost
                status = solver_status if solver_status in {"optimal", "timelimit", "gaplimit"} else "fallback"
                if status == "fallback":
                    reason = "SCIP status: " + solver_status
                break
            cuts.append(list(cycle))
            model.freeTransform()
            model.addCons(quicksum(variables[identifier] for identifier in cycle) <= len(cycle) - 1)
    else:
        raise ValueError("unknown partition solver backend")
    if status == "optimal":
        bound = cost
    result = {"schema_version": 2, "coverage_mode": "partition", "solver": backend,
              "status": status, "selected_ids": selected, "predicted_cost_us": cost,
              "objective_bound_us": bound,
              "relative_gap": None if bound is None else max(0.0, cost - bound) / max(abs(cost), 1e-12),
              "problem_sha256": problem.sha256, "pool_sha256": problem.pool_sha256,
              "cost_source": problem.cost_source, "time_limit_s": time_limit_s,
              "elapsed_s": time.monotonic() - start, "cycle_cuts": cuts, "fallback_reason": reason}
    result["solver_environment"] = solver_environment
    problem.check_solution(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("scip", "exhaustive"), default="scip")
    parser.add_argument("--time-limit", type=float, default=60.0)
    args = parser.parse_args()
    result = solve_partition(PartitionProblem.load(args.problem), args.backend, args.time_limit)
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
