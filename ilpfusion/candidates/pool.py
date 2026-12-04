"""Digest-checked unweighted pool access, without importing TensorFlow."""

import json
from pathlib import Path

from ilpfusion.benchmark.artifact import RUNTIME, sha256


class CandidatePool:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.root = self.path.parent
        self.data = json.loads(self.path.read_text())
        if (self.data.get("candidate_pool_schema_version") != 1
                or self.data.get("status") != "discovered_unweighted"):
            raise ValueError("expected unweighted candidate pool v1")
        for field in ("source", "normalized", "feeds", "analysis"):
            self.checked_path(self.data[field])
        self.analysis = json.loads(self.checked_path(self.data["analysis"]).read_text())
        if (self.analysis["context_sha256"] != self.data["context_sha256"]
                or self.analysis["operators"] != self.data["operators"]
                or self.analysis["normalized_graph_sha256"] != self.data["normalized"]["sha256"]):
            raise ValueError("pool analysis context mismatch")
        self.records = {}
        for record in self.data["candidates"]:
            if record["id"] in self.records:
                raise ValueError("duplicate candidate ID")
            saved = json.loads(self.checked_path({"path": record["artifact"],
                                                   "sha256": record["artifact_sha256"]}).read_text())
            if saved != {key: value for key, value in record.items() if key != "artifact_sha256"}:
                raise ValueError("candidate descriptor mismatch")
            self.checked_path(record["graph"])
            if (record["context_sha256"] != self.data["context_sha256"] or record["runtime"] != RUNTIME
                    or record["constant_binding"] != "boundary_arguments"
                    or record["selectable"] is not False or record["cost_us"] is not None):
                raise ValueError("candidate context/state mismatch")
            if (len(set(record["live_in"])) != len(record["live_in"])
                    or len(set(record["live_out"])) != len(record["live_out"])
                    or len(set(record["artifact_inputs"].values())) != len(record["live_in"])
                    or len(set(record["artifact_outputs"].values())) != len(record["live_out"])
                    or set(record["artifact_inputs"]) != set(record["live_in"])
                    or set(record["artifact_outputs"]) != set(record["live_out"])):
                raise ValueError("candidate ABI mismatch")
            self.records[record["id"]] = record

    @property
    def sha256(self):
        return sha256(self.path)

    def checked_path(self, entry):
        relative = Path(entry["path"])
        path = (self.root / relative).resolve()
        if (relative.is_absolute() or ".." in relative.parts or self.root not in path.parents
                or sha256(path) != entry["sha256"]):
            raise ValueError("pool artifact path/digest mismatch")
        return path

    def eligible_ids(self, validation_path):
        report = json.loads(Path(validation_path).read_text())
        if (report.get("pool_sha256") != self.sha256 or report.get("status") != "completed"
                or report.get("normalization", {}).get("passed") is not True):
            raise ValueError("backend validation does not match this pool")
        validated = {}
        for candidate in report["candidates"]:
            if candidate["id"] in validated or candidate["id"] not in self.records:
                raise ValueError("unknown or duplicate validation candidate")
            validated[candidate["id"]] = candidate.get("passed") is True
        eligible = {identifier for identifier, passed in validated.items() if passed}
        if any(record["kind"] == "original" and identifier not in eligible
               for identifier, record in self.records.items()):
            raise ValueError("all original units require successful backend validation")
        return eligible
