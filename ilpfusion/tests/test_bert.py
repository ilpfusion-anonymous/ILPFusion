import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("ILPFUSION_TF_TESTS") == "1", "requires installed TensorFlow 2.12")
class BertGraphTest(unittest.TestCase):
    def test_static_sequence_pooler_and_attention_mask(self):
        import numpy as np
        import tensorflow as tf
        from tensorflow.core.framework import graph_pb2

        from ilpfusion.candidates.export import export_pool
        from ilpfusion.examples.export_bert import BertConfig, export

        config = BertConfig(layers=2, hidden_size=16, heads=2, intermediate_size=32, vocabulary_size=256)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model"
            spec = export(model, 1, config=config)
            self.assertEqual(spec["sequence_length"], 128)
            pool = export_pool(model / "model.pb", model / "feeds.npz", spec["fetches"], root / "pool")
            group = spec["embedding_xla_groups"][0]
            self.assertTrue({group["pack"], group["sum"], *group["gathers"]} <= set(pool["operators"]))
            definition = graph_pb2.GraphDef.FromString((model / "model.pb").read_bytes())
            for node in definition.node:
                node.ClearField("device")
            graph = tf.Graph()
            with graph.as_default():
                tf.import_graph_def(definition, name="")
            cpu = tf.compat.v1.ConfigProto(device_count={"GPU": 0})
            with np.load(model / "feeds.npz") as archive, np.load(model / "numpy_reference.npz") as expected:
                feeds = dict(archive)
                with tf.compat.v1.Session(graph=graph, config=cpu) as session:
                    observed = session.run(spec["fetches"], feeds)
                    masked = feeds["attention_bias:0"][0, 0, 0] < 0
                    self.assertTrue(masked.any())
                    feeds["token_ids:0"][0, masked] = 102
                    changed = session.run(spec["fetches"], feeds)
                self.assertEqual(observed[0].shape, (1, 128, 16))
                self.assertEqual(observed[1].shape, (1, 16))
                for name, actual in zip(spec["fetches"], observed):
                    np.testing.assert_allclose(actual, expected[name], atol=1e-5, rtol=0)
                np.testing.assert_allclose(observed[0][:, ~masked], changed[0][:, ~masked], atol=1e-6, rtol=0)
                np.testing.assert_allclose(observed[1], changed[1], atol=1e-6, rtol=0)
