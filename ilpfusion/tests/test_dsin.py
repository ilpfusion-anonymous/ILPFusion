import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("ILPFUSION_TF_TESTS") == "1", "requires installed TensorFlow 2.12")
class DsinGraphTest(unittest.TestCase):
    def test_static_graph_matches_reference_and_declares_embedding_regions(self):
        import numpy as np
        import tensorflow as tf
        from tensorflow.core.framework import graph_pb2

        from ilpfusion.candidates.export import export_pool
        from ilpfusion.examples.export_dsin import export
        from ilpfusion.graph.semantics import host_input_indices

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            spec = export(model, batch=2)
            pool = export_pool(model / "model.pb", model / "feeds.npz", spec["fetches"], root / "pool")
            definition = graph_pb2.GraphDef.FromString((model / "model.pb").read_bytes())
            nodes = {node.name: node for node in definition.node}
            self.assertEqual({node.op for node in nodes.values()} & {"Mean", "Softmax", "Split"},
                             {"Mean", "Softmax", "Split"})
            self.assertTrue(any(node.op == "Split" and host_input_indices(node) == {0}
                                for node in nodes.values()))
            for group in spec["embedding_xla_groups"]:
                concat = nodes[group["concat"]]
                self.assertEqual(concat.op, "ConcatV2")
                self.assertTrue(set(group["gathers"]) <= set(concat.input[:-1]))
                self.assertTrue({group["concat"], *group["gathers"]} <= set(pool["operators"]))

            for node in definition.node:
                node.ClearField("device")
            graph = tf.Graph()
            with graph.as_default():
                tf.import_graph_def(definition, name="")
            config = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
            with np.load(model / "feeds.npz") as feeds, np.load(model / "numpy_reference.npz") as expected:
                with tf.compat.v1.Session(graph=graph, config=config) as session:
                    observed = session.run("prediction:0", dict(feeds))
                np.testing.assert_allclose(observed, expected["prediction:0"], atol=1e-5, rtol=0)
