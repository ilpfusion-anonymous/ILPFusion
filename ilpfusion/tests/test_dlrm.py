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


@unittest.skipUnless(os.environ.get("ILPFUSION_TF_TESTS") == "1", "set ILPFUSION_TF_TESTS=1 for installed TF")
class DlrmBatchNormGraphTest(unittest.TestCase):
    def test_export_preserves_inference_batchnorm_and_matches_reference(self):
        import numpy as np
        import tensorflow as tf
        from tensorflow.core.framework import graph_pb2

        from ilpfusion.candidates.export import export_pool
        from ilpfusion.examples.export_dlrm_batchnorm import export

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            spec = export(model, batch=4)
            pool = export_pool(model / "model.pb", model / "feeds.npz", spec["fetches"], root / "pool")
            definition = graph_pb2.GraphDef.FromString((model / "model.pb").read_bytes())
            nodes = {node.name: node for node in definition.node}
            self.assertEqual(spec["top_mlp"], [53, 128, 64, 1])
            self.assertEqual(spec["batchnorm"]["layers"], 3)
            for layer in ("bottom/layer_0", "top/layer_0", "top/layer_1"):
                with self.subTest(layer=layer):
                    scale = layer + "/batchnorm/mul"
                    offset = layer + "/batchnorm/add"
                    self.assertEqual(nodes[scale].input[0], layer + "/relu")
                    self.assertEqual(nodes[offset].input[0], scale)
                    self.assertIn(offset, pool["operators"])
            upper = tf.make_ndarray(nodes["interaction/upper_indices"].attr["value"].tensor)
            np.testing.assert_array_equal(upper, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15, 16, 17,
                                                  21, 22, 23, 28, 29, 35])

            self.check_prediction(definition, model)

    def test_original_keeps_scalar_interactions_and_custom_layer_widths(self):
        import numpy as np
        import tensorflow as tf
        from tensorflow.core.framework import graph_pb2

        from ilpfusion.candidates.export import export_pool
        from ilpfusion.examples.export_dlrm_batchnorm import export_original

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            spec = export_original(model, batch=4, categorical_features=3, embedding_table_size=7,
                                   bottom_mlp_units=(16, 8), top_mlp_units=(20, 10, 5, 1))
            pool = export_pool(model / "model.pb", model / "feeds.npz", spec["fetches"], root / "pool")
            definition = graph_pb2.GraphDef.FromString((model / "model.pb").read_bytes())
            nodes = {node.name: node for node in definition.node}
            self.assertEqual(spec["cardinalities"], [7, 7, 7])
            self.assertEqual(spec["bottom_mlp"], [13, 16, 8])
            self.assertEqual(spec["top_mlp"], [18, 20, 10, 5, 1])
            self.assertEqual(spec["batchnorm"]["layers"], 4)
            self.assertEqual(nodes["interaction/dots"].input[:], ["interaction/field_means"] * 2)
            self.assertIn("interaction/field_means", pool["operators"])
            biases = [tf.make_ndarray(node.attr["value"].tensor) for name, node in nodes.items()
                      if name.endswith("/bias_value")]
            self.assertEqual(len(biases), 7)  # Two bottom, four top, and one dense projection.
            self.assertTrue(all(np.any(bias != 0) for bias in biases))
            for layer in ("bottom/layer_0", "top/layer_0", "top/layer_1", "top/layer_2"):
                with self.subTest(layer=layer):
                    prefix = layer + "/batchnorm/"
                    for parameter in ("gamma", "beta", "moving_mean", "moving_variance"):
                        self.assertEqual(nodes[prefix + parameter].op, "Const")
                    unfused_ops = [name for name, node in nodes.items() if name.startswith(prefix) and node.op == "Rsqrt"]
                    self.assertEqual(len(unfused_ops), 1)
                    self.assertIn(unfused_ops[0], pool["operators"])
                    self.assertNotIn(prefix + "scale", nodes)
                    self.assertNotIn(prefix + "offset", nodes)
            upper = tf.make_ndarray(nodes["interaction/upper_indices"].attr["value"].tensor)
            np.testing.assert_array_equal(upper, [0, 1, 2, 3, 5, 6, 7, 10, 11, 15])

            self.check_prediction(definition, model)

    def check_prediction(self, definition, model):
        import numpy as np
        import tensorflow as tf

        for node in definition.node:
            node.ClearField("device")
        graph = tf.Graph()
        with graph.as_default():
            tf.import_graph_def(definition, name="")
        with np.load(model / "feeds.npz") as feeds, np.load(model / "numpy_reference.npz") as reference:
            config = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
            with tf.compat.v1.Session(graph=graph, config=config) as session:
                observed = session.run("prediction:0", dict(feeds))
            np.testing.assert_allclose(observed, reference["prediction:0"], atol=1e-5, rtol=0)


if __name__ == "__main__":
    unittest.main()
