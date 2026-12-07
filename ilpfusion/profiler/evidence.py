"""Validate device evidence before weights enter a solver or materializer."""

import json
import math
from pathlib import Path

from ilpfusion.benchmark.artifact import sha256
from ilpfusion.graph.analysis import digest_json
from .trace import METRIC, summarize_trace


def checked_file(root, entry):
    relative = Path(entry["path"])
    path = (Path(root) / relative).resolve()
    if (relative.is_absolute() or ".." in relative.parts or Path(root).resolve() not in path.parents
            or sha256(path) != entry["sha256"]):
        raise ValueError("profiling evidence path/digest mismatch")
    return path


def read_measurement(directory):
    directory = Path(directory).resolve()
    data = json.loads((directory / "result.json").read_text())
    if data.get("measurement_schema_version") != 1 or data.get("passed") is not True or data.get("metric") != METRIC:
        raise ValueError("invalid device measurement schema/status/metric")
    if digest_json(data["cache_context"]) != data["cache_key"]:
        raise ValueError("measurement context digest mismatch")
    for field in ("raw_trace", "worker", "manifest", "graph", "feeds", "reference"):
        checked_file(directory, data[field])
    worker = json.loads(checked_file(directory, data["worker"]).read_text())
    context = data["cache_context"]
    if (context["id"] != data["id"] or context["graph_sha256"] != data["graph"]["sha256"]
            or worker.get("passed") is not True or worker.get("comparison", {}).get("passed") is not True
            or worker["config"] != context["profile_context"]["config"]
            or worker["environment"] != context["profile_context"]["environment"]):
        raise ValueError("worker and measurement contexts disagree")
    empty = data.get("allow_empty_gpu", False)
    if empty:
        manifest = json.loads(checked_file(directory, data["manifest"]).read_text())
        if (worker.get("allow_empty_gpu") is not True or len(manifest["units"]) != 1
                or manifest["units"][0]["op"] != "Reshape" or manifest["units"][0]["kind"] != "original"):
            raise ValueError("zero GPU cost is allowed only for a verified Reshape view")
    parsed = summarize_trace(checked_file(directory, data["trace"]), worker["config"]["iterations"], empty)
    for key, value in parsed.items():
        if key == "stddev_us" and type(data.get(key)) in (int, float) and math.isclose(data[key], value, rel_tol=1e-12, abs_tol=1e-12):
            continue  # statistics implementations may round dispersion differently across Python versions.
        if data.get(key) != value:
            raise ValueError("stored measurement disagrees with GPU trace: " + key)
    return data


def measured_weights(cost_path, pool, validation_path):
    path = Path(cost_path).resolve()
    costs = json.loads(path.read_text())
    if (costs.get("cost_schema_version") != 1 or costs.get("cost_source") != "nsys_gpu"
            or costs.get("metric") != METRIC or costs.get("status") != "completed"
            or costs.get("pool_sha256") != pool.sha256
            or costs.get("validation_sha256") != sha256(validation_path)
            or costs.get("pool_context_sha256") != pool.data["context_sha256"]
            or digest_json(costs["profile_context"]) != costs["profile_context_sha256"]):
        raise ValueError("GPU cost provenance/metric mismatch")
    eligible = pool.eligible_ids(validation_path)
    if set(costs["costs_us"]) != set(costs["measurements"]) or not set(costs["costs_us"]) <= eligible:
        raise ValueError("GPU weights do not match available measurements")
    if any(record["kind"] == "original" and identifier not in costs["costs_us"]
           for identifier, record in pool.records.items()):
        raise ValueError("every original unit needs a valid GPU measurement")
    for identifier, entry in costs["measurements"].items():
        result_path = checked_file(path.parent, entry)
        measurement = read_measurement(result_path.parent)
        context = measurement["cache_context"]
        if (measurement["id"] != identifier
                or context["profile_context"] != costs["profile_context"]
                or context["pool_sha256"] != pool.sha256
                or context["validation_sha256"] != sha256(validation_path)
                or measurement["graph"]["sha256"] != pool.records[identifier]["graph"]["sha256"]):
            raise ValueError("candidate GPU measurement context mismatch")
        weight = costs["costs_us"][identifier]
        if (type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
                or (weight == 0 and pool.records[identifier]["backend"] != "tf_view")
                or weight != measurement["cost_us"]):
            raise ValueError("weight does not match its GPU trace median")
    evidence = {"costs_sha256": sha256(path), "profile_context_sha256": costs["profile_context_sha256"],
                "metric": METRIC, "cache_policy": costs["profile_context"]["config"]["cache_policy"]}
    return costs["costs_us"], evidence
