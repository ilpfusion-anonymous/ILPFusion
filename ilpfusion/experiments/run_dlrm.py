"""Build, optimize and benchmark a complete static small DLRM on both paths."""

import argparse
import json
from pathlib import Path
import shutil

from ilpfusion.examples.export_dlrm import export
from ilpfusion.candidates.export import export_pool
from ilpfusion.experiments.validate_candidates import validate_pool
from ilpfusion.profiler.config import ProfileConfig
from ilpfusion.profiler.pipeline import run_pipeline
from ilpfusion.benchmark.compare import compare
from ilpfusion.benchmark.artifact import write_manifest, sha256
from ilpfusion.benchmark.runtime import configure_tensorflow


def run(directory, solver_python, batch=128, prepared=None, profile_iterations=30, rounds=4,
        benchmark_iterations=300, trace_iterations=30, *, model_exporter=export, embedding_xla_only=False):
    """准备并优化 DLRM，然后对比 base compiler 和 ILPFusion 的推理性能。

    参数
        directory: 实验产物的根目录。目录必须为空，不存在时会自动创建。
        solver_python: 用于启动 SCIP 求解子进程的 Python 可执行文件，
            其环境需要安装 pyscipopt。
        batch: 每次整模型推理的固定样本数，默认为 128，必须为正整数。
        prepared: 可选的准备产物根目录，默认为 None。指定时复用其中的
            model/、pool/ 和 validation/，且模型的 batch 必须与本次一致。
        profile_iterations: 每个参与 profiling 的候选执行单元的 GPU 测量次数，
            默认为 30，至少为 3。测量结果用于估算 ILP 分区成本。
        rounds: 两条路径的整模型延迟对比轮数，默认为 4，至少为 2。
            每轮两条路径各运行一次 benchmark，执行顺序逐轮交替。
        benchmark_iterations: 每轮中每条路径在预热后的整模型计时次数，
            默认为 300，至少为 3。该阶段在无 profiler 的情况下采集端到端延迟。
        trace_iterations: 额外为每条路径采集 Nsight Systems trace 时的整模型
            推理次数，默认为 30，至少为 3。用于统计 GPU kernel 耗时和数量。
        model_exporter: 接收模型输出目录和 batch 的导出函数。默认为原有小型 DLRM。
            仅在未指定 prepared 时调用。
        embedding_xla_only: 对比 base compiler 和定向 embedding 融合的 ILPFusion + XLA。
    """
    # Configure growth before candidate tf.function tracing initializes CUDA.
    configure_tensorflow()
    root = Path(directory).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("DLRM experiment output directory must be empty")
    root.mkdir(parents=True, exist_ok=True)
    write_manifest(root / "experiment.json", {"passed": False, "status": "incomplete"})
    if prepared:
        for name in ("model", "pool", "validation"):
            shutil.copytree(Path(prepared) / name, root / name)
        specification = json.loads((root / "model/model.json").read_text())
        if specification["batch"] != batch:
            raise ValueError("prepared model batch differs from requested batch")
    else:
        specification = model_exporter(root / "model", batch)
        export_pool(root / "model/model.pb", root / "model/feeds.npz", specification["fetches"], root / "pool")
        validate_pool(root / "pool/pool.json", root / "validation")
    pool = json.loads((root / "pool/pool.json").read_text())
    if (pool["source"]["sha256"] != sha256(root / "model/model.pb")
            or pool["feeds"]["sha256"] != sha256(root / "model/feeds.npz")):
        raise ValueError("DLRM model and candidate pool differ")
    pipeline = run_pipeline(root / "pool/pool.json", root / "validation/validation.json", solver_python,
                            root / "plan", ProfileConfig(iterations=profile_iterations), root / "cost_cache.sqlite")
    report = compare(root / "model", root / "plan/bundle/manifest.json", root / "comparison", rounds,
                     benchmark_iterations, 30, trace_iterations, embedding_xla_only=embedding_xla_only)
    report["selected_units"] = [{"kind": record["kind"], "covers": record["covers"]} for record in pool["candidates"]
                                if record["id"] in pipeline["selected_ids"]]
    write_manifest(root / "experiment.json", report)
    return report


def experiment_parser(description, *, batches=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--solver-python", required=True)
    if batches is None:
        parser.add_argument("--batch", type=int, default=128)
    else:
        parser.add_argument("--batch", type=int, choices=batches, required=True)
    parser.add_argument("--prepared", help="optional previously generated model/, pool/, validation/")
    parser.add_argument("--profile-iterations", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--benchmark-iterations", type=int, default=300)
    parser.add_argument("--trace-iterations", type=int, default=30)
    return parser


def run_from_args(args, model_exporter):
    report = run(args.output_dir, args.solver_python, args.batch, args.prepared, args.profile_iterations,
                 args.rounds, args.benchmark_iterations, args.trace_iterations, model_exporter=model_exporter)
    print(json.dumps({key: report[key] for key in ("passed", "wall_speedup_base_over_ilpfusion", "summary", "selected_units")}, indent=2))


def main(*, model_exporter=export, description=__doc__):
    run_from_args(experiment_parser(description).parse_args(), model_exporter)


if __name__ == "__main__":
    main()
