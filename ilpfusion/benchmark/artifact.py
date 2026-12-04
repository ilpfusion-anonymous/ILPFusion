"""Versioned execution bundle, separate from the planner problem schema."""

import hashlib
import json
from pathlib import Path


RUNTIME = {"global_jit": "off", "meta_optimizer": False, "soft_placement": False,
           "tf32": False, "device": "/device:GPU:0"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("artifact_schema_version") != 1:
        raise ValueError("unsupported artifact_schema_version")
    if data.get("runtime") != RUNTIME:
        raise ValueError("unsupported runtime configuration")
    if data.get("coverage_mode") != "partition":
        raise ValueError("execution bundles require partition coverage")
    operators = data["operators"]
    units = data["units"]
    ids = [unit["id"] for unit in units]
    covers = [name for unit in units for name in unit["covers"]]
    if (not operators or len(operators) != len(set(operators))
            or len(ids) != len(set(ids)) or len(covers) != len(set(covers))
            or set(covers) != set(operators)):
        raise ValueError("units must form an exact partition of operators")
    if any(unit["kind"] not in {"original", "pattern", "instruction"}
           or not unit["covers"] for unit in units):
        raise ValueError("invalid execution unit")
    for field in ("graph", "feeds"):
        entry = data[field]
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("artifact paths must stay inside the bundle")
        actual = path.parent / relative
        if sha256(actual) != entry["sha256"]:
            raise ValueError(field + " SHA256 mismatch")
    inputs, outputs = data["inputs"], data["outputs"]
    if not inputs or not outputs:
        raise ValueError("empty input/output ABI")
    for names in (inputs, outputs, outputs.values()):
        for name in names:
            parts = name.rsplit(":", 1)
            if len(parts) != 2 or not parts[0] or not parts[1].isdigit():
                raise ValueError("tensor names must include explicit output ports")
    return data


def write_manifest(path, data):
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
