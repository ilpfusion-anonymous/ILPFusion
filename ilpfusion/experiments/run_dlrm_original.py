"""Compare base compiler and ILPFusion on DLRMOriginal with mean-pooled interactions."""

from functools import partial

from ilpfusion.examples.export_dlrm_batchnorm import ORIGINAL_DEFAULTS, export_original
from ilpfusion.experiments.run_dlrm import experiment_parser, run_from_args


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument("--categorical-features", type=int, default=ORIGINAL_DEFAULTS["categorical_features"],
                        help="number of categorical fields (default: %(default)s)")
    parser.add_argument("--embedding-table-size", type=int, default=ORIGINAL_DEFAULTS["embedding_table_size"],
                        help="rows per embedding table (default: %(default)s)")
    parser.add_argument("--bottom-mlp-units", type=int, nargs="+", default=ORIGINAL_DEFAULTS["bottom_mlp_units"],
                        help="widths of the bottom MLP layers (default: %(default)s)")
    parser.add_argument("--top-mlp-units", type=int, nargs="+", default=ORIGINAL_DEFAULTS["top_mlp_units"],
                        help="widths of the top MLP layers, ending in 1 (default: %(default)s)")
    args = parser.parse_args()
    model_options = {key: getattr(args, key) for key in ORIGINAL_DEFAULTS}
    run_from_args(args, partial(export_original, **model_options))


if __name__ == "__main__":
    main()
