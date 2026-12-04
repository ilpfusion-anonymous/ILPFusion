from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest

from ilpfusion.candidates.generate import EnumerationConfig
from ilpfusion.graph.tensors import tensor_name


class TensorNameTest(unittest.TestCase):
    def test_ports_and_invalid_inputs(self):
        self.assertEqual(str(tensor_name("scope/split:3", explicit=True)), "scope/split:3")
        self.assertEqual(str(tensor_name("op")), "op:0")
        for name in ("", "^op", "op:-1", "op:x", "op:1:2", "op:01", " op:0"):
            with self.assertRaises(ValueError):
                tensor_name(name)
        with self.assertRaises(ValueError):
            tensor_name("op", explicit=True)

    def test_bounded_enumeration_configuration(self):
        for change in ({"max_nodes": 1}, {"max_nodes": 65}, {"max_per_seed": 0},
                       {"whitelist": ("MatMul",)}, {"snapshot_sizes": (1,)},
                       {"max_nodes": True}, {"whitelist": ("Mul", "Mul")}):
            with self.assertRaises(ValueError):
                replace(EnumerationConfig(), **change).validate()


@unittest.skipUnless(os.environ.get("ILPFUSION_TF_TESTS") == "1", "set ILPFUSION_TF_TESTS=1 with installed TF")
class GraphCandidatesTest(unittest.TestCase):
    def setUp(self):
        from ilpfusion.experiments.export_execution_demo import build_graph
        from ilpfusion.graph.analysis import GraphAnalysis
        from ilpfusion.candidates.generate import generate_candidates

        self.Analysis = GraphAnalysis
        self.generate = generate_candidates
        self.graph, shapes, _, _ = build_graph("unfused", 4, 16, 8)
        self.specs = {name: {"shape": shape, "dtype": "float32"} for name, shape in shapes.items()}

    def analysis(self, fetches=("out:0",)):
        return self.Analysis(self.graph, self.specs, fetches)

    def node(self, name):
        return next(node for node in self.graph.node if node.name == name)

    def test_toy_conflicts_are_emitted_without_mutation(self):
        from ilpfusion.backends.candidate_graph import build_candidate_graph

        original = self.graph.SerializeToString(deterministic=True)
        analysis = self.analysis()
        normalized = analysis.graph_def().SerializeToString(deterministic=True)
        candidates = self.generate(analysis)
        self.assertEqual(len([c for c in candidates if c.kind == "original"]), 4)
        self.assertEqual({c.covers for c in candidates if c.kind == "pattern"}, {("mm", "bias")})
        ks = {c.covers for c in candidates if c.kind == "instruction"}
        self.assertIn(("bias", "sigmoid", "out"), ks)
        self.assertIn(("sigmoid", "out"), ks)
        self.assertEqual(candidates, self.generate(analysis))
        for candidate in candidates:
            artifact = build_candidate_graph(analysis, candidate)
            self.assertEqual(set(artifact.inputs), set(candidate.live_in))
            self.assertEqual(set(artifact.outputs), set(candidate.live_out))
            self.assertFalse(candidate.to_dict()["selectable"])
        self.assertEqual(self.graph.SerializeToString(deterministic=True), original)
        self.assertEqual(analysis.graph_def().SerializeToString(deterministic=True), normalized)

    def test_both_patterns_and_internal_fetch_rules(self):
        from ilpfusion.experiments.export_execution_demo import build_graph
        from ilpfusion.backends.tensorflow_ops import float_op

        self.graph, shapes, _, _ = build_graph("relu_unfused", 4, 16, 8)
        self.specs = {name: {"shape": shape, "dtype": "float32"} for name, shape in shapes.items()}
        patterns = lambda fetches: {c.pattern for c in self.generate(self.analysis(fetches)) if c.kind == "pattern"}
        self.assertEqual(patterns(("out:0",)), {"MatMul_BiasAdd", "MatMul_BiasAdd_Relu"})
        self.assertEqual(patterns(("out:0", "bias:0")), {"MatMul_BiasAdd"})
        self.assertEqual(patterns(("out:0", "mm:0")), set())
        self.graph.node.append(float_op("branch", "Tanh", ["bias:0"]))
        self.assertEqual(patterns(("out:0", "branch:0")), {"MatMul_BiasAdd"})

    def test_external_consumers_and_multiple_outputs(self):
        from ilpfusion.backends.tensorflow_ops import float_op

        self.graph.node.append(float_op("branch", "Tanh", ["mm:0"]))
        analysis = self.analysis(("out:0", "branch:0", "bias:0", "sigmoid:0"))
        candidates = self.generate(analysis)
        self.assertFalse(any(c.kind == "pattern" for c in candidates))
        cluster = next(c for c in candidates if c.covers == ("bias", "sigmoid", "out"))
        self.assertEqual(set(cluster.live_out), {"bias:0", "sigmoid:0", "out:0"})
        # Each boundary input appears once even if an op consumes it twice.
        self.node("out").input[:] = ["sigmoid:0", "sigmoid:0"]
        del self.specs["scale:0"]
        singleton = next(c for c in self.generate(self.analysis()) if c.covers == ("out",))
        self.assertEqual(singleton.live_in, ("sigmoid:0",))

    def test_identity_n_ports_and_alias_fetch_mapping(self):
        import tensorflow as tf
        from ilpfusion.backends.tensorflow_ops import node, float_op

        route = node("route", "IdentityN", ["x:0", "w:0"])
        route.attr["T"].list.type.extend([tf.float32.as_datatype_enum] * 2)
        self.graph.node.append(route)
        self.graph.node.append(float_op("alias", "Identity", ["route:1"]))
        self.node("mm").input[:] = ["route:0", "alias:0"]
        analysis = self.analysis(("out:0", "route:1"))
        self.assertEqual(analysis.fetch_map["route:1"], "w:0")
        self.assertEqual(analysis.aliases["alias:0"], "w:0")
        self.assertNotIn("route", analysis.nodes)
        self.assertEqual(tuple(analysis.nodes["mm"].input), ("x:0", "w:0"))
        with self.assertRaisesRegex(ValueError, "invalid fetch tensor"):
            self.analysis(("out:0", "route:2"))

    def test_specialization_pruning_and_constants_are_not_billed(self):
        import tensorflow as tf
        from ilpfusion.backends.tensorflow_ops import float_op

        self.node("x").attr["shape"].shape.dim[0].size = -1
        self.graph.node.append(float_op("dead", "Exp", ["x:0"]))
        bias = self.node("b")
        bias.op = "Const"
        bias.attr.clear()
        bias.attr["dtype"].type = tf.float32.as_datatype_enum
        bias.attr["value"].tensor.CopyFrom(tf.make_tensor_proto([0.1] * 8, dtype=tf.float32))
        del self.specs["b:0"]
        original = self.graph.SerializeToString(deterministic=True)
        analysis = self.analysis()
        self.assertIn("dead", analysis.pruned_nodes)
        self.assertEqual(analysis.tensors["x:0"].shape, (4, 16))
        self.assertNotIn("b", analysis.operators)
        n = next(c for c in self.generate(analysis) if c.kind == "pattern")
        self.assertIn("b:0", n.live_in)
        bias.attr["value"].tensor.CopyFrom(tf.make_tensor_proto([0.2] * 8, dtype=tf.float32))
        self.assertNotEqual(analysis.context_sha256, self.analysis().context_sha256)
        # The only change to source was the explicit Const edit above.
        self.assertNotEqual(self.graph.SerializeToString(deterministic=True), original)
        self.assertEqual(self.node("x").attr["shape"].shape.dim[0].size, -1)

    def test_transpose_is_not_a_pattern(self):
        self.node("mm").attr["transpose_a"].b = True
        x = self.node("x")
        x.attr["shape"].shape.dim[0].size = 16
        x.attr["shape"].shape.dim[1].size = 4
        self.specs["x:0"]["shape"] = [16, 4]
        self.assertFalse(any(c.kind == "pattern" for c in self.generate(self.analysis())))

    def test_unsupported_semantics_and_malformed_graphs_fail(self):
        from tensorflow.core.framework import graph_pb2

        original = self.graph.SerializeToString()
        for modification, message in ((lambda: setattr(self.node("sigmoid"), "op", "Exp"), "unsupported reachable op"),
                                      (lambda: self.node("sigmoid").input.append("^w"), "control edges"),
                                      (lambda: setattr(self.node("mm"), "device", "/device:CPU:0"), "GPU:0"),
                                      (lambda: setattr(self.node("mm"), "device", "/device:GPU:1"), "GPU:0"),
                                      (lambda: self.node("mm").attr["_XlaCompile"].__setattr__("b", True), "precompiled"),
                                      (lambda: self.node("sigmoid").input.__setitem__(0, "absent:0"), "missing"),
                                      (lambda: self.node("sigmoid").input.__setitem__(0, "out:0"), "cycle")):
            self.graph = graph_pb2.GraphDef.FromString(original)
            modification()
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.analysis()
        self.graph = graph_pb2.GraphDef.FromString(original)
        with self.assertRaisesRegex(ValueError, "invalid fetch"):
            self.analysis(("out:1",))
        with self.assertRaisesRegex(ValueError, "shape conflicts"):
            self.Analysis(self.graph, {**self.specs, "x:0": {"shape": [3, 16], "dtype": "float32"}}, ("out:0",))
        with self.assertRaises(ValueError):
            self.Analysis(self.graph, {**self.specs, "x:0": {"shape": [4, 16], "dtype": "float64"}}, ("out:0",))
        with self.assertRaises(ValueError):
            self.Analysis(self.graph, {name: spec for name, spec in self.specs.items() if name != "w:0"}, ("out:0",))

    def test_contraction_and_joint_quotient_cycles(self):
        from tensorflow.core.framework import graph_pb2
        from ilpfusion.backends.tensorflow_ops import float_op, placeholder

        analysis = self.analysis()
        self.assertFalse(analysis.contraction_is_acyclic({"bias", "out"}))
        self.assertTrue(analysis.contraction_is_acyclic({"sigmoid", "out"}))
        graph = graph_pb2.GraphDef()
        graph.node.extend([placeholder("x", [4]), float_op("a1", "Relu", ["x:0"]),
                           float_op("b1", "Sigmoid", ["x:0"]),
                           float_op("a2", "AddV2", ["a1:0", "b1:0"]),
                           float_op("b2", "Mul", ["a1:0", "b1:0"])])
        analysis = self.Analysis(graph, {"x:0": {"shape": [4], "dtype": "float32"}}, ("a2:0", "b2:0"))
        self.assertTrue(analysis.contraction_is_acyclic({"a1", "a2"}))
        self.assertTrue(analysis.contraction_is_acyclic({"b1", "b2"}))
        self.assertIsNone(analysis.quotient_order({"a1": "a", "a2": "a", "b1": "b", "b2": "b"}))

    def test_k_limits_and_deduplication(self):
        from tensorflow.core.framework import graph_pb2
        from ilpfusion.backends.tensorflow_ops import float_op, placeholder

        graph = graph_pb2.GraphDef()
        graph.node.append(placeholder("x", [4]))
        for index in range(20):
            graph.node.append(float_op("r%d" % index, "Relu", ["r%d:0" % (index - 1) if index else "x:0"]))
        analysis = self.Analysis(graph, {"x:0": {"shape": [4], "dtype": "float32"}}, ("r19:0",))
        ks = [c for c in self.generate(analysis, EnumerationConfig(max_nodes=4, max_per_seed=1)) if c.kind == "instruction"]
        self.assertLessEqual(len(ks), 20)
        self.assertTrue(all(2 <= len(c.covers) <= 4 for c in ks))
        self.assertEqual(len({c.covers for c in ks}), len(ks))

    def test_export_pool_schema_and_reproducibility(self):
        import numpy as np
        from ilpfusion.candidates.export import export_pool
        from ilpfusion.candidates.tensorflow_generator import TensorFlowCandidateGenerator
        from ilpfusion.interfaces import GraphSpec

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "source.pb").write_bytes(self.graph.SerializeToString())
            np.savez(directory / "feeds.npz", **{name: np.ones(spec["shape"], dtype=np.float32)
                                                for name, spec in self.specs.items()})
            pools = [export_pool(directory / "source.pb", directory / "feeds.npz", ["out:0"], directory / str(i))
                     for i in (0, 1)]
            self.assertEqual(pools[0], pools[1])
            specs = TensorFlowCandidateGenerator(directory / "adapter").generate(GraphSpec(
                str(directory / "source.pb"), str(directory / "feeds.npz"), ("out:0",)))
            self.assertEqual([spec.id for spec in specs], [candidate["id"] for candidate in pools[0]["candidates"]])
            self.assertTrue(all(Path(spec.artifact).is_file() for spec in specs))
            for candidate in pools[0]["candidates"]:
                self.assertIsNone(candidate["cost_us"])
                self.assertFalse(candidate["selectable"])
                self.assertTrue((directory / "0" / candidate["artifact"]).exists())
            with self.assertRaises(FileExistsError):
                export_pool(directory / "source.pb", directory / "feeds.npz", ["out:0"], directory / "0")


@unittest.skipUnless(os.environ.get("ILPFUSION_GPU_TESTS") == "1", "set ILPFUSION_GPU_TESTS=1 with CUDA TF 2.12")
class CandidateGPUIntegrationTest(unittest.TestCase):
    def test_discovered_artifacts_reload_with_multiple_outputs(self):
        import numpy as np
        from ilpfusion.benchmark.runtime import configure_tensorflow
        from ilpfusion.experiments.export_execution_demo import build_graph
        from ilpfusion.candidates.export import export_pool
        from ilpfusion.experiments.validate_candidates import validate_pool
        from ilpfusion.backends.tensorflow_ops import node, float_op

        tf = configure_tensorflow()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(os.environ.get("ILPFUSION_CANDIDATE_OUTPUT", temporary))
            directory.mkdir(parents=True, exist_ok=True)
            graph, shapes, _, _ = build_graph("unfused", 4, 16, 8)
            rng = np.random.default_rng(321)
            feeds = {name: rng.normal(0, 0.2, shape).astype(np.float32) for name, shape in shapes.items()}
            # Exercise constant-as-argument binding and IdentityN port aliases
            # with the same candidate pool size as the unwrapped toy.
            bias = next(n for n in graph.node if n.name == "b")
            bias.op = "Const"
            bias.attr.clear()
            bias.attr["dtype"].type = tf.float32.as_datatype_enum
            bias.attr["value"].tensor.CopyFrom(tf.make_tensor_proto(feeds.pop("b:0")))
            route = node("route", "IdentityN", ["x:0", "w:0"])
            route.attr["T"].list.type.extend([tf.float32.as_datatype_enum] * 2)
            graph.node.append(route)
            graph.node.append(float_op("alias_out", "Identity", ["out:0"]))
            next(n for n in graph.node if n.name == "mm").input[:] = ["route:0", "route:1"]
            next(n for n in graph.node if n.name == "x").attr["shape"].shape.dim[0].size = -1
            (directory / "source.pb").write_bytes(graph.SerializeToString())
            np.savez(directory / "feeds.npz", **feeds)
            pool = export_pool(directory / "source.pb", directory / "feeds.npz",
                               ["alias_out:0", "route:1"], directory / "pool")
            report = validate_pool(directory / "pool/pool.json", directory / "validated")
            self.assertTrue(report["passed"], json.dumps(report, indent=2))
            self.assertEqual(len(report["candidates"]), len(pool["candidates"]))
            multiple = export_pool(directory / "source.pb", directory / "feeds.npz",
                                   ["bias:0", "sigmoid:0", "alias_out:0", "route:1"], directory / "multi_pool")
            candidate = next(c for c in multiple["candidates"] if c["covers"] == ("bias", "sigmoid", "out"))
            self.assertEqual(len(candidate["live_out"]), 3)
            self.assertEqual(set(candidate["artifact_outputs"].values()),
                             {"ilpfusion_call:0", "ilpfusion_call:1", "ilpfusion_call:2"})
            report = validate_pool(directory / "multi_pool/pool.json", directory / "multi_validated", [candidate["id"]])
            self.assertTrue(report["passed"], json.dumps(report, indent=2))


if __name__ == "__main__":
    unittest.main()
