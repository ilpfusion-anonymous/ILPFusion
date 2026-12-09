"""Run the base compiler versus targeted ILPFusion + XLA paper benchmark."""

from functools import partial
import json

from ilpfusion.examples.export_bert import export as export_bert
from ilpfusion.examples.export_dlrm_batchnorm import export_original
from ilpfusion.examples.export_dsin import export as export_dsin
from ilpfusion.experiments.run_dlrm import experiment_parser, run


def main():
    models = {"dlrm": (partial(export_original, parameter_seed_batch=128), (64, 1024)),
              "dsin": (export_dsin, (64, 1024)), "bert": (export_bert, (1, 16))}
    batches = tuple(sorted({batch for _, sizes in models.values() for batch in sizes}))
    parser = experiment_parser(__doc__, batches=batches)
    parser.add_argument("--model", required=True, choices=models)
    args = parser.parse_args()
    exporter, allowed_batches = models[args.model]
    if args.batch not in allowed_batches:
        parser.error(f"{args.model} paper presets use batch sizes {allowed_batches[0]} and {allowed_batches[1]}")
    report = run(args.output_dir, args.solver_python, args.batch, args.prepared, args.profile_iterations,
                 args.rounds, args.benchmark_iterations, args.trace_iterations,
                 model_exporter=exporter, embedding_xla_only=True)
    keys = ("passed", "wall_speedup_base_over_embedding_xla", "summary")
    print(json.dumps({key: report[key] for key in keys}, indent=2))


if __name__ == "__main__":
    main()
