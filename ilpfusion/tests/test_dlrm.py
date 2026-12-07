from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from ilpfusion.profiler.trace import summarize_trace
from ilpfusion.partition import PartitionProblem, solve_partition
from ilpfusion.planner import Candidate, Problem
from ilpfusion.tests.test_profiler import trace_fixture


class ViewCostTest(unittest.TestCase):
    def test_zero_device_work_requires_explicit_view_semantics(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "trace.sqlite"
            trace_fixture(path)
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL")
            with self.assertRaises(ValueError):
                summarize_trace(path, 3)
            view = summarize_trace(path, 3, allow_empty_gpu=True)
            self.assertEqual(view["cost_us"], 0)
            self.assertEqual({s["kernel_count"] for s in view["samples"]}, {0})
        candidate = Candidate("view", "original", ("reshape",), 0.0, "GraphDef", "tf_view", "view.json")
        problem = PartitionProblem(("reshape",), (candidate,), (), "a" * 64, "b" * 64, "c" * 64)
        self.assertEqual(solve_partition(problem, "exhaustive")["predicted_cost_us"], 0)
        with self.assertRaises(ValueError):
            replace(problem, candidates=(replace(candidate, backend="tf_native"),)).validate()
        with self.assertRaises(ValueError):
            Problem(("reshape",), (candidate,)).validate()


@unittest.skipUnless(os.environ.get("ILPFUSION_TF_TESTS") == "1", "set ILPFUSION_TF_TESTS=1 for installed TF")
class DlrmGraphTest(unittest.TestCase):
    def setUp(self):
        from ilpfusion.examples.export_dlrm import export
        from ilpfusion.graph.analysis import GraphAnalysis
        from tensorflow.core.framework import graph_pb2

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.spec = export(self.root, batch=8)
        self.graph = graph_pb2.GraphDef.FromString((self.root / "model.pb").read_bytes())
        self.Analysis = GraphAnalysis

    def test_complete_architecture_and_integer_abi(self):
        analysis = self.Analysis(self.graph, self.spec["feed_specs"], self.spec["fetches"])
        self.assertEqual(self.spec["op_counts"]["GatherV2"], 5)
        self.assertEqual(self.spec["op_counts"]["BatchMatMulV2"], 1)
        self.assertEqual(len(analysis.operators), 21)
        self.assertEqual(analysis.tensors["ids_0:0"].dtype, "int32")
        self.assertEqual(analysis.tensors["top/layer_1/sigmoid:0"].shape, (8, 1))
        self.assertEqual(analysis.fetch_map, {"prediction:0": "top/layer_1/sigmoid:0"})

    def test_host_metadata_and_duplicate_execution_inputs(self):
        from ilpfusion.candidates.generate import generate_candidates
        from ilpfusion.backends.candidate_graph import build_candidate_graph

        analysis = self.Analysis(self.graph, self.spec["feed_specs"], self.spec["fetches"])
        candidates = generate_candidates(analysis)
        gather = next(c for c in candidates if c.covers == ("embedding_0",))
        artifact = build_candidate_graph(analysis, gather)
        axis = analysis.nodes["embedding_0"].input[2]
        placeholder = artifact.inputs[axis].rsplit(":", 1)[0]
        self.assertEqual(next(n.device for n in artifact.graph_def.node if n.name == placeholder), "/device:CPU:0")
        dots = next(c for c in candidates if c.covers == ("interaction/dots",))
        artifact = build_candidate_graph(analysis, dots)
        execution = next(n for n in artifact.graph_def.node if n.name == "interaction/dots")
        self.assertEqual(len(dots.live_in), 1)
        self.assertEqual(len(execution.input), 2)
        self.assertEqual(execution.input[0], execution.input[1])
        view = next(c for c in candidates if c.covers == ("interaction/flatten",))
        self.assertEqual(view.backend, "tf_view")

    def test_base_and_ilp_runtime_configs_differ_explicitly(self):
        import tensorflow as tf
        from ilpfusion.benchmark.runtime import session_config

        strict = session_config(tf)
        base = session_config(tf, "base_compiler")
        self.assertTrue(strict.graph_options.rewrite_options.disable_meta_optimizer)
        self.assertFalse(base.graph_options.rewrite_options.disable_meta_optimizer)
        self.assertEqual(base.graph_options.optimizer_options.global_jit_level, tf.compat.v1.OptimizerOptions.ON_2)

    def test_nonconstant_shape_metadata_is_rejected(self):
        import tensorflow as tf
        from ilpfusion.backends.tensorflow_ops import placeholder

        node = next(n for n in self.graph.node if n.name == "interaction/flatten")
        node.input[1] = "runtime_shape:0"
        self.graph.node.append(placeholder("runtime_shape", [2], tf.int32))
        with self.assertRaisesRegex(ValueError, "static integer Const"):
            self.Analysis(self.graph, {**self.spec["feed_specs"], "runtime_shape:0": {"shape": [2], "dtype": "int32"}},
                          self.spec["fetches"])


if __name__ == "__main__":
    unittest.main()
