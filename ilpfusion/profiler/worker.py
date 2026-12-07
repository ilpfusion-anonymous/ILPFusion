"""Synchronized NVTX samples; run under `nsys profile --trace=cuda,nvtx`.

GPU compilation, numeric checks and warmup precede cudaProfilerStart. Inputs
bind the same GraphDef ABI to persistent GPU session-tensor readers. Uploads and
H2D/DtoH are excluded; a flush cannot be undone by re-uploading input arrays.
"""

import argparse
import csv
import ctypes
import ctypes.util
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

from ilpfusion.benchmark.artifact import RUNTIME, read_manifest, write_manifest
from ilpfusion.benchmark.runtime import configure_tensorflow, session_config
from ilpfusion.benchmark.verify_equivalence import compare_files
from .config import ProfileConfig


def cuda_runtime():
    return ctypes.CDLL(ctypes.util.find_library("cudart") or "/usr/local/cuda/lib64/libcudart.so")


def checked(code):
    if code != 0:
        raise RuntimeError("CUDA runtime error %d" % code)


def pci_key(value):
    domain, bus, device = value.lower().split(":")
    return int(domain, 16), int(bus, 16), device


def environment(config):
    tf = configure_tensorflow()
    runtime = cuda_runtime()
    pci = ctypes.create_string_buffer(64)
    checked(runtime.cudaDeviceGetPCIBusId(pci, len(pci), 0))
    l2, version = ctypes.c_int(), ctypes.c_int()
    checked(runtime.cudaDeviceGetAttribute(ctypes.byref(l2), 38, 0))  # cudaDevAttrL2CacheSize, CUDA 11.8 headers
    checked(runtime.cudaRuntimeGetVersion(ctypes.byref(version)))
    lines = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,pci.bus_id",
                                     "--format=csv,noheader,nounits"], text=True)
    match = [row for row in csv.reader(lines.splitlines()) if pci_key(row[3].strip()) == pci_key(pci.value.decode())]
    if len(match) != 1:
        raise RuntimeError("cannot identify the CUDA device via PCI bus ID")
    gpu = dict(zip(("uuid", "name", "driver_version", "pci_bus_id"), (value.strip() for value in match[0])))
    effective = 0 if config.cache_policy == "hot" else config.flush_bytes or max(16 * 1024 * 1024, 2 * l2.value)
    if config.cache_policy == "flush_l2" and (l2.value <= 0 or effective <= l2.value or effective % 4):
        raise ValueError("flush buffer must exceed measured L2 and be a multiple of four bytes")
    binary = Path(tf.__file__).parent / "libtensorflow_cc.so.2"
    binary_info = None
    if binary.exists():
        digest = hashlib.sha256()
        with binary.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        binary_info = {"size": binary.stat().st_size, "sha256": digest.hexdigest()}
    return {"tf_version": tf.__version__, "tf_git_version": tf.version.GIT_VERSION,
            "tf_build": tf.sysconfig.get_build_info(), "tf_binary": binary_info,
            "python_version": platform.python_version(), "gpu": gpu, "l2_bytes": l2.value,
            "cuda_runtime_version": version.value, "effective_flush_bytes": effective,
            "runtime": RUNTIME, "session_config_sha256": hashlib.sha256(session_config(tf).SerializeToString()).hexdigest(),
            "environment": {name: os.environ.get(name, "") for name in
                            ("TF_XLA_FLAGS", "XLA_FLAGS", "CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "LD_LIBRARY_PATH")}}


def run(directory, config, expected_environment):
    tf = configure_tensorflow()
    import numpy as np
    from google.protobuf import text_format
    from tensorflow.core.framework import graph_pb2

    actual_environment = environment(config)
    if actual_environment != expected_environment:
        raise RuntimeError("profiling environment changed since context capture")
    directory = Path(directory).resolve()
    manifest = read_manifest(directory / "manifest.json")
    definition = graph_pb2.GraphDef.FromString((directory / manifest["graph"]["path"]).read_bytes())
    runtime = cuda_runtime()
    nvtx = ctypes.CDLL(ctypes.util.find_library("nvToolsExt") or "/usr/local/cuda/lib64/libnvToolsExt.so.1")
    nvtx.nvtxRangePushA.argtypes = [ctypes.c_char_p]
    with np.load(directory / manifest["feeds"]["path"], allow_pickle=False) as archive:
        feeds = dict(archive)
    graph = tf.Graph()
    for name, spec in manifest["inputs"].items():
        if list(feeds[name].shape) != spec["shape"] or str(feeds[name].dtype) != spec["dtype"]:
            raise ValueError("profiling feed specialization mismatch")
    scope = "ilpfusion_profile_aux"
    while any(node.name == scope or node.name.startswith(scope + "/") for node in definition.node):
        scope += "_"
    with graph.as_default(), tf.device("/GPU:0"), tf.name_scope(scope):
        upload_inputs = {}
        for name, spec in manifest["inputs"].items():
            with tf.device(manifest.get("input_devices", {}).get(name, "/device:GPU:0")):
                upload_inputs[name] = tf.compat.v1.placeholder(tf.dtypes.as_dtype(spec["dtype"]), spec["shape"])
        upload_ops = {}
        for name, tensor in upload_inputs.items():
            with tf.device(manifest.get("input_devices", {}).get(name, "/device:GPU:0")):
                upload_ops[name] = tf.compat.v1.get_session_handle(tf.identity(tensor))
        warm_input = tf.compat.v1.placeholder(tf.float32, [1024, 1024])
        warm_output = tf.matmul(warm_input, warm_input)
        flush_done, initializer = None, None
        if config.cache_policy == "flush_l2":
            buffer = tf.Variable(tf.ones([actual_environment["effective_flush_bytes"] // 4]), trainable=False)
            initializer = tf.compat.v1.variables_initializer([buffer])
            with tf.control_dependencies([buffer.assign_add(tf.ones_like(buffer))]):
                flush_done = tf.reduce_sum(buffer.read_value())  # scalar fetch synchronizes the full buffer traversal
    metadata = tf.compat.v1.RunMetadata()
    wall_samples = []
    with tf.compat.v1.Session(graph=graph, config=session_config(tf)) as session:
        resident_handles = session.run(upload_ops, feed_dict={upload_inputs[name]: value for name, value in feeds.items()})
        for name, handle in resident_handles.items():
            expected = manifest.get("input_devices", {}).get(name, "/device:GPU:0")
            if expected.rsplit("/", 1)[-1] not in handle.handle.rsplit(";", 1)[-1]:
                raise RuntimeError("candidate input memory placement changed: " + name)
        # Directly feeding TensorHandles into ordinary Placeholders can trigger
        # runtime DtoD copies. GetSessionTensor forwards the stored GPU buffer
        # by reference, matching a real graph edge from its producer.
        resident_feeds, input_map = {}, {}
        with graph.as_default(), tf.name_scope(scope + "/readers"):
            for name, handle in resident_handles.items():
                holder, reader = tf.compat.v1.get_session_tensor(handle.handle, tf.dtypes.as_dtype(manifest["inputs"][name]["dtype"]))
                reader.set_shape(manifest["inputs"][name]["shape"])
                resident_feeds[holder] = handle.handle
                input_map[name] = reader
        with graph.as_default():
            tf.import_graph_def(definition, input_map=input_map, name="")
        fetches = {name: graph.get_tensor_by_name(target) for name, target in manifest["outputs"].items()}
        for _ in range(config.gpu_warmup):
            session.run(warm_output, {warm_input: np.ones([1024, 1024], dtype=np.float32)})
        if initializer is not None:
            session.run(initializer)
        for _ in range(config.warmup):
            session.run(fetches, feed_dict=resident_feeds)
        outputs = session.run(fetches, feed_dict=resident_feeds, run_metadata=metadata,
                              options=tf.compat.v1.RunOptions(output_partition_graphs=True))
        np.savez(directory / "outputs.npz", **outputs)
        comparison = compare_files(directory / "reference.npz", directory / "outputs.npz", strict_max_abs=1e-4)
        if not comparison["passed"]:
            raise RuntimeError("profiled artifact failed numerical equivalence")
        partition_nodes = {node.name: node for partition in metadata.partition_graphs for node in partition.node}
        for unit in manifest["units"]:
            executed = partition_nodes.get(unit["execution_node"])
            if executed is None or executed.op != unit["op"] or "GPU:0" not in executed.device:
                raise RuntimeError("profiled execution boundary/device changed")
            if unit["kind"] == "instruction" and not executed.attr["_XlaMustCompile"].b:
                raise RuntimeError("XLA compilation intent was lost")
        for i, partition in enumerate(metadata.partition_graphs):
            (directory / ("partition_%d.pbtxt" % i)).write_text(text_format.MessageToString(partition))
        checked(runtime.cudaDeviceSynchronize())
        checked(runtime.cudaProfilerStart())
        try:
            for i in range(config.iterations):
                if flush_done is not None:
                    nvtx.nvtxRangePushA(("ilpfusion.flush.%d" % i).encode())
                    try:
                        session.run(flush_done)
                        checked(runtime.cudaDeviceSynchronize())
                    finally:
                        nvtx.nvtxRangePop()
                nvtx.nvtxRangePushA(("ilpfusion.sample.%d" % i).encode())
                start = time.perf_counter_ns()
                try:
                    session.run(fetches, feed_dict=resident_feeds)
                    checked(runtime.cudaDeviceSynchronize())
                finally:
                    wall_samples.append((time.perf_counter_ns() - start) / 1000.0)
                    nvtx.nvtxRangePop()
        finally:
            checked(runtime.cudaProfilerStop())
        for handle in resident_handles.values():
            handle.delete()
    write_manifest(directory / "worker.json", {"passed": True, "comparison": comparison,
                   "config": config.to_dict(), "environment": actual_environment,
                   "wall_samples_us": wall_samples, "input_residency": config.input_residency,
                   "allow_empty_gpu": manifest.get("allow_empty_gpu", False),
                   "gpu_work_timing": "requires_nsight_trace"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--environment-output")
    parser.add_argument("--directory")
    parser.add_argument("--expected-environment")
    args = parser.parse_args()
    config = ProfileConfig(**json.loads(Path(args.config).read_text()))
    config.validate()
    if args.environment_output:
        write_manifest(args.environment_output, environment(config))
    else:
        run(args.directory, config, json.loads(Path(args.expected_environment).read_text()))


if __name__ == "__main__":
    main()
