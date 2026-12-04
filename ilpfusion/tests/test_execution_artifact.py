import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ilpfusion.benchmark.artifact import RUNTIME, read_manifest, sha256, write_manifest


HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class ArtifactTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "model.pb").write_bytes(b"graph fixture")
        (self.root / "feeds.npz").write_bytes(b"feeds fixture")
        self.manifest = {"artifact_schema_version": 1, "runtime": RUNTIME,
                         "coverage_mode": "partition", "operators": ["out"],
                         "units": [{"id": "k", "kind": "instruction", "covers": ["out"]}],
                         "graph": {"path": "model.pb", "sha256": sha256(self.root / "model.pb")},
                         "feeds": {"path": "feeds.npz", "sha256": sha256(self.root / "feeds.npz")},
                         "inputs": {"input:0": {"shape": [4], "dtype": "float32"}},
                         "outputs": {"output:0": "call:1"}}
        self.path = self.root / "manifest.json"

    def test_manifest_roundtrip_preserves_ports(self):
        write_manifest(self.path, self.manifest)
        self.assertEqual(read_manifest(self.path), self.manifest)

    def test_tampered_graph_and_feeds_are_rejected(self):
        write_manifest(self.path, self.manifest)
        for name in ("model.pb", "feeds.npz"):
            original = (self.root / name).read_bytes()
            (self.root / name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                read_manifest(self.path)
            (self.root / name).write_bytes(original)

    def test_unknown_version_runtime_and_missing_port_are_rejected(self):
        for change in ({"artifact_schema_version": 99}, {"runtime": {"global_jit": "on"}},
                       {"outputs": {"out:0": "call"}}, {"inputs": {}},
                       {"coverage_mode": "mixed_cover"}, {"units": []},
                       {"units": self.manifest["units"] * 2},
                       {"graph": {"path": "../outside", "sha256": "unknown"}}):
            with self.subTest(change=change):
                write_manifest(self.path, {**self.manifest, **change})
                with self.assertRaises(ValueError):
                    read_manifest(self.path)


@unittest.skipUnless(HAS_NUMPY, "NumPy absent; numerical checks run in TF container")
class EquivalenceTest(unittest.TestCase):
    def test_all_outputs_shapes_dtypes_finiteness_and_tolerances(self):
        import numpy as np
        from ilpfusion.benchmark.verify_equivalence import compare_outputs

        reference = {"a:0": np.array([0, 1], dtype=np.float32),
                     "split:1": np.array([2], dtype=np.float32)}
        self.assertTrue(compare_outputs(reference, reference)["passed"])
        bad_values = ({"a:0": reference["a:0"]},
                      {**reference, "a:0": np.ones([2, 1], dtype=np.float32)},
                      {**reference, "a:0": reference["a:0"].astype(np.float64)},
                      {**reference, "a:0": np.array([np.nan, 1], dtype=np.float32)},
                      {**reference, "a:0": np.array([np.inf, 1], dtype=np.float32)})
        for actual in bad_values:
            with self.assertRaises(ValueError):
                compare_outputs(reference, actual)
        changed = {**reference, "split:1": np.array([3], dtype=np.float32)}
        self.assertFalse(compare_outputs(reference, changed)["passed"])
        changed = {**reference, "split:1": np.array([2.0001], dtype=np.float32)}
        self.assertTrue(compare_outputs(reference, changed)["passed"])
        self.assertFalse(compare_outputs(reference, changed, strict_max_abs=1e-5)["passed"])
        with self.assertRaises(ValueError):
            compare_outputs(reference, reference, atol=float("nan"))
        extreme = compare_outputs({"a:0": np.array([0], dtype=np.float32)},
                                  {"a:0": np.array([np.finfo(np.float32).max], dtype=np.float32)})
        self.assertFalse(extreme["passed"])
        self.assertTrue(np.isfinite(extreme["outputs"]["a:0"]["max_relative_error"]))


@unittest.skipUnless(os.environ.get("ILPFUSION_GPU_TESTS") == "1", "set ILPFUSION_GPU_TESTS=1 in TF 2.12 GPU environment")
class ExecutionGPUIntegrationTest(unittest.TestCase):
    def test_fresh_process_reload_and_boundaries(self):
        from ilpfusion.experiments.run_execution_demo import run_demo

        # Keep all evidence when the caller supplies a directory.
        with tempfile.TemporaryDirectory() as temporary:
            output = os.environ.get("ILPFUSION_TEST_OUTPUT", temporary)
            report = run_demo(output, samples=3)
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["cases"]), 3)
            for case in report["cases"]:
                self.assertEqual(set(case["comparisons"]), {"pattern_xla", "matmul_xla", "relu_pattern"})
            self._assert_bad_artifacts_rejected(Path(output) / "sample_0")

    def _assert_bad_artifacts_rejected(self, case):
        import numpy as np
        from tensorflow.core.framework import graph_pb2

        # Importing TF here occurs only after every successful fresh-process run.
        # Each rejection is still checked in another process with an empty registry.
        manifest = json.loads((case / "pattern_xla.manifest.json").read_text())
        with np.load(case / "feeds.npz", allow_pickle=False) as archive:
            feeds = dict(archive)
        feeds["x:0"] = feeds["x:0"][:1]
        np.savez(case / "bad_feeds.npz", **feeds)
        wrong_shape = {**manifest, "feeds": {"path": "bad_feeds.npz", "sha256": sha256(case / "bad_feeds.npz")}}
        write_manifest(case / "wrong_shape.json", wrong_shape)
        graph = graph_pb2.GraphDef.FromString((case / "pattern_xla.pb").read_bytes())
        del graph.library.function[:]
        (case / "missing_function.pb").write_bytes(graph.SerializeToString())
        missing_function = {**manifest, "graph": {"path": "missing_function.pb",
                                                  "sha256": sha256(case / "missing_function.pb")}}
        write_manifest(case / "missing_function.json", missing_function)
        for filename, error in (("wrong_shape.json", "specialization mismatch"),
                                ("missing_function.json", "missing explicit XLA function")):
            process = subprocess.run([sys.executable, "-m", "ilpfusion.benchmark.run_artifact",
                                      "--manifest", str(case / filename),
                                      "--output-dir", str(case / "rejected_run")],
                                     capture_output=True, text=True)
            self.assertNotEqual(process.returncode, 0)
            self.assertIn(error, process.stderr)


if __name__ == "__main__":
    unittest.main()
