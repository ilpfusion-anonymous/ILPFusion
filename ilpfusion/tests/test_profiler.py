from dataclasses import replace
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from ilpfusion.benchmark.artifact import sha256, write_manifest
from ilpfusion.graph.analysis import digest_json
from ilpfusion.profiler.config import ProfileConfig
from ilpfusion.profiler.cost_cache import CostCache
from ilpfusion.profiler.evidence import read_measurement
from ilpfusion.profiler.trace import METRIC, summarize_trace


PROCESS = 8 << 24


def trace_fixture(path):
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("""
            CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, globalTid INTEGER);
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, deviceId INTEGER, streamId INTEGER,
                                                       globalPid INTEGER, demangledName INTEGER);
        """)
        for i in range(3):
            start = i * 100000
            connection.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)",
                               (start, start + 50000, "ilpfusion.sample.%d" % i, None, PROCESS + 42))
            # Two kernels on different streams overlap. Sum=12 us, span=8 us.
            for a, b, stream in ((1000, 7000, 1), (3000, 9000, 2)):
                connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)",
                                   (start + a, start + b, 0, stream, PROCESS, 1))
        connection.execute("INSERT INTO StringIds VALUES (?,?)", (1, "test_kernel"))
        # A flush kernel outside sample ranges must never enter the weight.
        connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)",
                           (60000, 90000, 0, 1, PROCESS, 1))


class ProfilerEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        trace_fixture(self.directory / "trace.sqlite")

    def test_kernel_sum_span_and_flush_exclusion(self):
        result = summarize_trace(self.directory / "trace.sqlite", 3)
        self.assertEqual(result["cost_us"], 12)
        self.assertEqual(result["samples"][0]["gpu_span_us"], 8)
        self.assertEqual(result["samples"][0]["wall_range_us"], 50)
        self.assertEqual(result["excluded_kernel_count"], 1)

    def test_missing_device_work_and_bad_boundaries_fail_closed(self):
        path = self.directory / "trace.sqlite"
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start < 50000")
        with self.assertRaisesRegex(ValueError, "no GPU kernels"):
            summarize_trace(path, 3)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)", (-1, 1000, 0, 1, PROCESS, 1))
        with self.assertRaisesRegex(ValueError, "crosses"):
            summarize_trace(path, 3)

    def test_nvtx_ids_duplicates_and_foreign_processes(self):
        path = self.directory / "trace.sqlite"
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("INSERT INTO StringIds VALUES (?,?)", (2, "ilpfusion.sample.0"))
            connection.execute("UPDATE NVTX_EVENTS SET text=NULL,textId=2 WHERE start=0")
            connection.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)", (2000, 8000, 0, 1, PROCESS + (1 << 24), 1))
        self.assertEqual(summarize_trace(path, 3)["cost_us"], 12)
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)", (0, 50000, "ilpfusion.sample.0", None, PROCESS + 42))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_trace(path, 3)

    def test_cache_preserves_and_rechecks_trace_evidence(self):
        config = ProfileConfig(iterations=3)
        context = {"profile_context": {"config": config.to_dict(), "environment": {"gpu": "test"}},
                   "id": "test", "graph_sha256": None}
        for filename in ("trace.nsys-rep", "manifest.json", "candidate.pb", "feeds.npz", "reference.npz"):
            (self.directory / filename).write_bytes(b"unit test fixture")
        context["graph_sha256"] = sha256(self.directory / "candidate.pb")
        write_manifest(self.directory / "worker.json", {"passed": True, "comparison": {"passed": True},
                       "config": config.to_dict(), "environment": context["profile_context"]["environment"]})
        result = {"measurement_schema_version": 1, "passed": True, "id": "test", "cache_context": context,
                  "cache_key": digest_json(context), **summarize_trace(self.directory / "trace.sqlite", 3)}
        for field, filename in (("trace", "trace.sqlite"), ("raw_trace", "trace.nsys-rep"),
                                ("worker", "worker.json"), ("manifest", "manifest.json"), ("graph", "candidate.pb"),
                                ("feeds", "feeds.npz"), ("reference", "reference.npz")):
            result[field] = {"path": filename, "sha256": sha256(self.directory / filename)}
        write_manifest(self.directory / "result.json", result)
        cache = CostCache(self.directory / "cache.sqlite")
        cache.put(self.directory)
        self.assertEqual(cache.get(result["cache_key"]), self.directory)
        self.assertIsNone(cache.get("unknown"))
        # Even if someone updates file digests, the stored cost must match the
        # recomputed median from the device trace.
        result["cost_us"] = 1.0
        write_manifest(self.directory / "result.json", result)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            read_measurement(self.directory)
        self.assertIsNone(cache.get(result["cache_key"]))

    def test_configuration_and_metric_are_explicit(self):
        for changes in ({"iterations": 2}, {"cache_policy": "unknown"}, {"warmup": 0},
                        {"gpu_warmup": 0}, {"flush_bytes": 100}, {"iterations": True}, {"input_residency": "host"}):
            with self.assertRaises(ValueError):
                replace(ProfileConfig(), **changes).validate()
        self.assertEqual(METRIC, "median_gpu_kernel_sum_us")


@unittest.skipUnless(os.environ.get("ILPFUSION_PROFILE_TESTS") == "1", "set ILPFUSION_PROFILE_TESTS=1 with GPU, Nsight and SCIP")
class ProfilerGPUIntegrationTest(unittest.TestCase):
    def test_real_weights_reach_solver_and_materializer(self):
        from ilpfusion.profiler.micro_benchmarker import profile_pool
        from ilpfusion.candidates.pool import CandidatePool
        from ilpfusion.build_partition import build_problem
        from ilpfusion.profiler.pipeline import run_pipeline
        from ilpfusion.experiments.export_partition_toy import export
        from ilpfusion.candidates.export import export_pool
        from ilpfusion.experiments.validate_candidates import validate_pool

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(os.environ.get("ILPFUSION_PROFILE_OUTPUT", temporary))
            root.mkdir(parents=True, exist_ok=True)
            export(root / "model")
            spec = json.loads((root / "model/model.json").read_text())
            export_pool(root / "model/source.pb", root / "model/feeds.npz", spec["fetches"], root / "pool")
            validate_pool(root / "pool/pool.json", root / "validation")
            pool_path, validation = root / "pool/pool.json", root / "validation/validation.json"
            config = ProfileConfig(iterations=5, warmup=3, gpu_warmup=2)
            cache = root / "cache.sqlite"
            report = profile_pool(pool_path, validation, root / "hot", config, cache)
            self.assertFalse(report["failures"], json.dumps(report["failures"]))
            self.assertTrue(report["usable_for_partition"])
            cached = profile_pool(pool_path, validation, root / "cached", config, cache)
            self.assertEqual(cached["costs_us"], report["costs_us"])
            self.assertEqual(len(cached["cache_hits"]), len(report["costs_us"]))
            pool = CandidatePool(pool_path)
            mm = next(identifier for identifier, record in pool.records.items() if record["covers"] == ["mm"])
            worker = json.loads((root / "hot/measurements" / mm / "worker.json").read_text())
            self.assertEqual(worker["input_residency"], "gpu_session_tensor_readers")
            with closing(sqlite3.connect(root / "hot/measurements" / mm / "trace.sqlite")) as connection:
                copies = connection.execute("""SELECT count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                    WHERE m.copyKind IN (1,8) AND EXISTS (SELECT 1 FROM NVTX_EVENTS n
                    WHERE n.text LIKE 'ilpfusion.sample.%' AND m.start >= n.start AND m.end <= n.end)""").fetchone()[0]
            self.assertEqual(copies, 0, "timed MatMul must reuse GPU input buffers without HtoD/DtoD copies")
            flushed = profile_pool(pool_path, validation, root / "flush", replace(config, cache_policy="flush_l2"), cache, [mm])
            self.assertFalse(flushed["failures"])
            self.assertFalse(flushed["cache_hits"])
            self.assertGreater(flushed["profile_context"]["environment"]["effective_flush_bytes"],
                               flushed["profile_context"]["environment"]["l2_bytes"])
            problem = build_problem(pool_path, validation, root / "hot/costs.json")
            self.assertEqual(problem.cost_source, "nsys_gpu")
            pipeline = run_pipeline(pool_path, validation, os.environ["ILPFUSION_SCIP_PYTHON"],
                                    root / "real_plan", cost_path=root / "hot/costs.json")
            self.assertTrue(pipeline["passed"])
            self.assertEqual(pipeline["cost_source"], "nsys_gpu")
            self.assertTrue(json.loads((root / "real_plan/bundle/verification.json").read_text())["passed"])
            corrupted = json.loads((root / "hot/costs.json").read_text())
            corrupted["costs_us"][mm] *= 2
            write_manifest(root / "hot/tampered.json", corrupted)
            with self.assertRaisesRegex(ValueError, "median"):
                build_problem(pool_path, validation, root / "hot/tampered.json")
            with self.assertRaisesRegex(ValueError, "every original"):
                build_problem(pool_path, validation, root / "flush/costs.json")


if __name__ == "__main__":
    unittest.main()
