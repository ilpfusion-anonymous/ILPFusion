"""Compare base compiler and ILPFusion on DLRMAccurate with inference BatchNorm."""

from ilpfusion.examples.export_dlrm_batchnorm import export
from ilpfusion.experiments import run_dlrm


def main():
    run_dlrm.main(model_exporter=export, description=__doc__)


if __name__ == "__main__":
    main()
