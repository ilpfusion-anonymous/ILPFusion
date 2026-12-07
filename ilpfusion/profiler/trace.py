"""Read real Nsight SQLite CUDA kernel records inside synchronized NVTX ranges."""

import math
from contextlib import closing
from pathlib import Path
import sqlite3
import statistics


METRIC = "median_gpu_kernel_sum_us"


def summarize_trace(path, iterations, allow_empty_gpu=False):
    if type(iterations) is not int or iterations < 3:
        raise ValueError("at least three device samples are required")
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "NVTX_EVENTS" not in tables or ("CUPTI_ACTIVITY_KIND_KERNEL" not in tables and not allow_empty_gpu):
            raise ValueError("no usable NVTX/CUDA GPU kernel trace; wall-time fallback is forbidden")
        strings = dict(connection.execute("SELECT id,value FROM StringIds")) if "StringIds" in tables else {}
        ranges = {}
        for event in connection.execute("SELECT * FROM NVTX_EVENTS ORDER BY start"):
            text = event["text"] or strings.get(event["textId"], "")
            if not text.startswith("ilpfusion.sample."):
                continue
            try:
                index = int(text.rsplit(".", 1)[1])
            except ValueError as exc:
                raise ValueError("invalid sample NVTX label") from exc
            if index in ranges or event["end"] is None or event["end"] <= event["start"]:
                raise ValueError("duplicate or incomplete sample range")
            ranges[index] = dict(event)
        if set(ranges) != set(range(iterations)):
            raise ValueError("missing or unexpected sample ranges")
        ordered = [ranges[i] for i in range(iterations)]
        if any(a["end"] > b["start"] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("overlapping sample ranges")
        kernels = [dict(row) for row in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")] if "CUPTI_ACTIVITY_KIND_KERNEL" in tables else []
    samples, assigned = [], 0
    devices = set()
    for index, event in enumerate(ordered):
        selected = []
        # Nsight global IDs encode the process in the high bits and the thread
        # in the low 24 bits. CUDA may launch from a TF executor thread.
        process = event["globalTid"] & ~((1 << 24) - 1)
        for kernel in kernels:
            if kernel["globalPid"] != process:
                continue
            if kernel["start"] < event["end"] and kernel["end"] > event["start"]:
                if kernel["start"] < event["start"] or kernel["end"] > event["end"]:
                    raise ValueError("GPU kernel crosses a sample boundary; execution was not synchronized")
                if kernel["end"] <= kernel["start"]:
                    raise ValueError("nonpositive device kernel duration")
                devices.add(kernel["deviceId"])
                selected.append({"name": strings.get(kernel.get("demangledName"), "unknown"),
                                 "start_ns": kernel["start"], "end_ns": kernel["end"],
                                 "stream_id": kernel["streamId"], "device_id": kernel["deviceId"]})
        if not selected and not allow_empty_gpu:
            raise ValueError("sample has no GPU kernels; no fabricated cost is allowed")
        total = sum(kernel["end_ns"] - kernel["start_ns"] for kernel in selected) / 1000.0
        span = (max(kernel["end_ns"] for kernel in selected) - min(kernel["start_ns"] for kernel in selected)) / 1000.0 if selected else 0.0
        samples.append({"index": index, "gpu_kernel_sum_us": total, "gpu_span_us": span,
                        "wall_range_us": (event["end"] - event["start"]) / 1000.0,
                        "kernel_count": len(selected), "kernels": selected})
        assigned += len(selected)
    if len(devices) != 1 and not (allow_empty_gpu and not devices):
        raise ValueError("profiling requires exactly one GPU")
    values = [sample["gpu_kernel_sum_us"] for sample in samples]
    median = statistics.median(values)
    if not math.isfinite(median) or median < 0 or (median == 0 and not allow_empty_gpu):
        raise ValueError("invalid GPU median")
    return {"metric": METRIC, "cost_us": median, "samples": samples, "sample_count": len(samples),
            "min_us": min(values), "max_us": max(values), "stddev_us": statistics.pstdev(values),
            "mad_us": statistics.median(abs(value - median) for value in values),
            "excluded_kernel_count": len(kernels) - assigned, "trace_parser_version": 1}
