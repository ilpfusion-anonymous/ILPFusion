"""Whole-model inference for base compiler and ILP plans with optional auto-JIT.

Wall runs have no profiler. Separate --trace runs collect device work under
Nsight. Inputs are resident GPU buffers; output DtoH and synchronization are
included in wall latency. Compilation/upload/warmup are excluded in both modes.
"""

import argparse
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from ilpfusion.benchmark.artifact import read_manifest, sha256, write_manifest
from ilpfusion.benchmark.runtime import configure_tensorflow, session_config
from ilpfusion.profiler.worker import cuda_runtime, checked


def run(graph_path, feeds_path, fetch_map, directory, mode, iterations=200, warmup=30, trace=False, units=()):
    if iterations < 3 or warmup < 1:
        raise ValueError("iterations >=3 and warmup >=1 required")
    tf = configure_tensorflow(mode)
    import numpy as np
    from google.protobuf import text_format
    from tensorflow.core.framework import graph_pb2

    definition = graph_pb2.GraphDef.FromString(Path(graph_path).read_bytes())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with np.load(feeds_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    expected = {node.name + ":0": node for node in definition.node if node.op == "Placeholder"}
    if arrays.keys() != expected.keys():
        raise ValueError("model feeds must match Placeholder tensors")
    for name, value in arrays.items():
        node = expected[name]
        if (tf.dtypes.as_dtype(node.attr["dtype"].type).name != str(value.dtype)
                or tuple(tf.TensorShape(node.attr["shape"].shape).as_list()) != value.shape
                or not np.isfinite(value).all()):
            raise ValueError("model feed specialization mismatch")
    graph = tf.Graph()
    scope = "ilpfusion_benchmark_aux"
    while any(node.name == scope or node.name.startswith(scope + "/") for node in definition.node):
        scope += "_"
    with graph.as_default(), tf.device("/GPU:0"), tf.name_scope(scope):
        upload = {name: tf.compat.v1.placeholder(tf.dtypes.as_dtype(value.dtype), value.shape)
                  for name, value in arrays.items()}
        store = {name: tf.compat.v1.get_session_handle(tf.identity(tensor)) for name, tensor in upload.items()}
    runtime = cuda_runtime()
    nvtx = None
    if trace:
        nvtx = ctypes.CDLL(ctypes.util.find_library("nvToolsExt") or "/usr/local/cuda/lib64/libnvToolsExt.so.1")
        nvtx.nvtxRangePushA.argtypes = [ctypes.c_char_p]
    metadata = tf.compat.v1.RunMetadata()
    config = session_config(tf, mode)
    samples = []
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        handles = session.run(store, {upload[name]: value for name, value in arrays.items()})
        if any("GPU:0" not in handle.handle for handle in handles.values()):
            raise RuntimeError("model input was not uploaded to GPU:0")
        readers, feeds = {}, {}
        with graph.as_default(), tf.name_scope(scope + "/readers"):
            for name, handle in handles.items():
                holder, value = tf.compat.v1.get_session_tensor(handle.handle, tf.dtypes.as_dtype(arrays[name].dtype))
                value.set_shape(arrays[name].shape)
                readers[name], feeds[holder] = value, handle.handle
        with graph.as_default():
            tf.import_graph_def(definition, input_map=readers, name="")
        fetches = {name: graph.get_tensor_by_name(value) for name, value in fetch_map.items()}
        for _ in range(warmup):
            session.run(fetches, feeds)
        outputs = session.run(fetches, feeds, run_metadata=metadata,
                              options=tf.compat.v1.RunOptions(output_partition_graphs=True))
        partition_nodes = {node.name: node for partition in metadata.partition_graphs for node in partition.node}
        if mode == "ilpfusion":
            for unit in units:
                actual = partition_nodes.get(unit["execution_node"])
                if actual is None or actual.op != unit["op"] or "GPU:0" not in actual.device:
                    raise RuntimeError("selected execution unit changed during benchmark")
        checked(runtime.cudaDeviceSynchronize())
        if trace:
            checked(runtime.cudaProfilerStart())
        try:
            for index in range(iterations):
                if trace:
                    nvtx.nvtxRangePushA(("ilpfusion.sample.%d" % index).encode())
                start = time.perf_counter_ns()
                session.run(fetches, feeds)
                checked(runtime.cudaDeviceSynchronize())
                samples.append((time.perf_counter_ns() - start) / 1000.0)
                if trace:
                    nvtx.nvtxRangePop()
        finally:
            if trace:
                checked(runtime.cudaProfilerStop())
        for handle in handles.values():
            handle.delete()
    np.savez(directory / "outputs.npz", **outputs)
    for index, partition in enumerate(metadata.partition_graphs):
        (directory / ("partition_%d.pbtxt" % index)).write_text(text_format.MessageToString(partition))
    ops = {}
    for node in partition_nodes.values():
        ops[node.op] = ops.get(node.op, 0) + 1
    gpu_details = [tf.config.experimental.get_device_details(device) for device in tf.config.list_physical_devices("GPU")]
    report = {"mode": mode, "trace_enabled": trace, "tf_version": tf.__version__, "tf_build": tf.sysconfig.get_build_info(),
              "gpu": gpu_details, "tf_xla_flags": os.environ["TF_XLA_FLAGS"], "session_config": str(config),
              "graph_sha256": sha256(graph_path), "feeds_sha256": sha256(feeds_path), "tf32": False,
              "input_policy": "persistent_gpu_session_tensors", "outputs_include_dtoh": True,
              "warmup": warmup, "iterations": iterations, "wall_samples_us": samples,
              "wall_median_us": statistics.median(samples), "wall_p90_us": float(np.percentile(samples, 90)),
              "partition_op_counts": ops,
              "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True).strip()}
    write_manifest(directory / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph")
    parser.add_argument("--feeds")
    parser.add_argument("--fetch", action="append")
    parser.add_argument("--manifest")
    parser.add_argument("--mode", choices=("base_compiler", "ilpfusion", "ilpfusion_post_xla", "unfused"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.mode == "ilpfusion_post_xla" and not args.manifest:
        parser.error("--mode ilpfusion_post_xla requires --manifest")
    units = ()
    if args.manifest:
        manifest = read_manifest(args.manifest)
        root = Path(args.manifest).parent
        graph, feeds = root / manifest["graph"]["path"], root / manifest["feeds"]["path"]
        fetch_map, units = manifest["outputs"], manifest["units"]
    else:
        graph, feeds, fetch_map = args.graph, args.feeds, {name: name for name in args.fetch}
    result = run(graph, feeds, fetch_map, args.output_dir, args.mode, args.iterations, args.warmup, args.trace, units)
    print(json.dumps({key: result[key] for key in ("mode", "trace_enabled", "wall_median_us", "partition_op_counts")}, indent=2))


if __name__ == "__main__":
    main()
