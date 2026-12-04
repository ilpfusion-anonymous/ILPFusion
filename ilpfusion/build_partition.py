"""Bind validated artifacts to mock or digest-checked real GPU costs."""

import argparse
import json
from pathlib import Path

from .benchmark.artifact import sha256, write_manifest
from .candidates.pool import CandidatePool
from .graph.tensors import tensor_name
from .partition import PartitionProblem
from .planner import Candidate


def dependencies(analysis):
    operators = set(analysis["operators"])
    return tuple(sorted({(tensor_name(edge["tensor"]).node, edge["consumer"])
                         for edge in analysis["edges"] if tensor_name(edge["tensor"]).node in operators
                         and edge["consumer"] in operators}))


def build_problem(pool_path, validation_path, cost_path):
    pool = CandidatePool(pool_path)
    eligible = pool.eligible_ids(validation_path)
    costs = json.loads(Path(cost_path).read_text())
    source = costs.get("cost_source")
    evidence = None
    if source == "mock":
        if set(costs["costs_us"]) != eligible:
            raise ValueError("explicit mock costs must match exactly the validated candidate IDs")
        weights = costs["costs_us"]
    elif source == "nsys_gpu":
        from .profiler.evidence import measured_weights
        weights, evidence = measured_weights(cost_path, pool, validation_path)
    else:
        raise ValueError("unknown cost source")
    candidates = tuple(Candidate(
        id=record["id"], kind=record["kind"], covers=tuple(record["covers"]),
        cost_us=weights[record["id"]], ir=record["ir"], backend=record["backend"],
        artifact=record["artifact"]) for record in pool.records.values() if record["id"] in weights)
    problem = PartitionProblem(tuple(pool.data["operators"]), candidates, dependencies(pool.analysis),
                               pool.sha256, pool.data["context_sha256"], sha256(validation_path),
                               cost_source=source, profile_evidence=evidence)
    problem.validate()
    return problem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--costs", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_manifest(args.output, build_problem(args.pool, args.validation, args.costs).to_dict())


if __name__ == "__main__":
    main()
