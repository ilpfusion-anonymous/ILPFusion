"""Versioned compiler/solver interchange and the paper's mixed-cover model."""

import argparse
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class Candidate:
    id: str
    kind: str  # original | pattern | instruction
    covers: tuple
    cost_us: float
    ir: str
    backend: str
    artifact: str  # opaque handle consumed by the future materializer


@dataclass(frozen=True)
class Problem:
    operators: tuple
    candidates: tuple
    schema_version: int = 1

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        problem = cls(tuple(data["operators"]), tuple(
            Candidate(**{**c, "covers": tuple(c["covers"])})
            for c in data["candidates"]), data["schema_version"])
        problem.validate()
        return problem

    def validate(self):
        if self.schema_version != 1:
            raise ValueError("unsupported schema_version")
        if not self.operators or any(not isinstance(r, str) or not r for r in self.operators):
            raise ValueError("operators must contain nonempty string IDs")
        if len(set(self.operators)) != len(self.operators):
            raise ValueError("duplicate operator IDs")
        ids = [c.id for c in self.candidates]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("candidate IDs must be unique nonempty strings")
        for c in self.candidates:
            if c.kind not in {"original", "pattern", "instruction"}:
                raise ValueError("unknown candidate kind: " + c.kind)
            if not c.covers or len(set(c.covers)) != len(c.covers):
                raise ValueError("empty or duplicate coverage: " + c.id)
            if not set(c.covers) <= set(self.operators):
                raise ValueError("unknown covered operator: " + c.id)
            if not math.isfinite(c.cost_us) or c.cost_us <= 0:
                raise ValueError("cost_us must be finite and positive: " + c.id)
            if not all(isinstance(s, str) and s for s in (c.ir, c.backend, c.artifact)):
                raise ValueError("missing backend/materialization metadata: " + c.id)
            if c.kind == "original" and len(c.covers) != 1:
                raise ValueError("original candidates must cover one operator")
        for r in self.operators:
            if sum(c.kind == "original" and r in c.covers for c in self.candidates) != 1:
                raise ValueError("each operator needs exactly one original candidate: " + r)

    def adjacency(self):
        """Return both directions of the ILP-Graph's bipartite edges."""
        return ({c.id: list(c.covers) for c in self.candidates},
                {r: [c.id for c in self.candidates if r in c.covers]
                 for r in self.operators})

    def check_selection(self, selected):
        """Validate solver output before passing opaque handles to a backend."""
        self.validate()
        selected = list(selected)
        if len(selected) != len(set(selected)):
            raise ValueError("duplicate selected IDs")
        by_id = {c.id: c for c in self.candidates}
        if not set(selected) <= set(by_id):
            raise ValueError("unknown selected candidate")
        chosen = [by_id[i] for i in selected]
        for r in self.operators:
            covering = [c for c in chosen if r in c.covers]
            if not covering:
                raise ValueError("uncovered operator: " + r)
            if any(c.kind == "pattern" for c in covering) and len(covering) != 1:
                raise ValueError("pattern exclusivity violation: " + r)
        return sum(c.cost_us for c in chosen)


def solve(problem, backend="scip"):
    problem.validate()
    cs = problem.candidates
    if backend == "exhaustive":
        if len(cs) > 20:
            raise ValueError("exhaustive backend is limited to 20 candidates")
        best = None
        for bits in itertools.product((0, 1), repeat=len(cs)):
            selected = [c.id for c, bit in zip(cs, bits) if bit]
            try:
                cost = problem.check_selection(selected)
            except ValueError:
                continue
            if best is None or cost < best[0]:
                best = (cost, selected)
        cost, selected = best  # originals guarantee feasibility
        status = "optimal"
    elif backend == "scip":
        try:
            from pyscipopt import Model, quicksum
        except ImportError as exc:
            raise RuntimeError("SCIP backend requires pyscipopt; see ilpfusion/requirements-solver.txt") from exc
        model = Model("ILPFusion")
        model.hideOutput()
        variables = {c.id: model.addVar(name="c%d" % i, vtype="B")
                     for i, c in enumerate(cs)}
        model.setObjective(quicksum(c.cost_us * variables[c.id] for c in cs), "minimize")
        for r in problem.operators:
            covering = [c for c in cs if r in c.covers]
            patterns = [c for c in covering if c.kind == "pattern"]
            others = [c for c in covering if c.kind != "pattern"]
            p = quicksum(variables[c.id] for c in patterns)
            o = quicksum(variables[c.id] for c in others)
            model.addCons(p + o >= 1)
            model.addCons(p <= 1)
            model.addCons(o <= len(others) * (1 - p))
        model.optimize()
        status = str(model.getStatus())
        if status != "optimal":
            raise RuntimeError("SCIP did not prove optimality: " + status)
        selected = [c.id for c in cs if model.getVal(variables[c.id]) > 0.5]
        cost = problem.check_selection(selected)
    else:
        raise ValueError("unknown solver backend: " + backend)
    return {"schema_version": 1, "solver": backend, "status": status,
            "selected_ids": selected, "predicted_cost_us": cost}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("scip", "exhaustive"), default="scip")
    args = parser.parse_args()
    result = solve(Problem.load(args.problem), args.backend)
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
