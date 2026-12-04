"""Compare all named outputs, rejecting shape/dtype changes and NaN/Inf."""

import argparse
import json
import math


def compare_outputs(reference, actual, atol=1e-4, rtol=1e-4, strict_max_abs=None):
    import numpy as np

    for tolerance in (atol, rtol, strict_max_abs):
        if tolerance is not None and (not math.isfinite(tolerance) or tolerance < 0):
            raise ValueError("tolerances must be finite and nonnegative")
    if not reference or set(reference) != set(actual):
        raise ValueError("output names differ or no outputs")
    report = {}
    for name in reference:
        expected, observed = reference[name], actual[name]
        if expected.shape != observed.shape or expected.dtype != observed.dtype:
            raise ValueError("output shape/dtype mismatch: " + name)
        if expected.dtype != np.float32:
            raise ValueError("this verifier supports FP32 outputs only: " + name)
        if not np.isfinite(expected).all() or not np.isfinite(observed).all():
            raise ValueError("nonfinite output: " + name)
        error = np.abs(observed.astype(np.float64) - expected.astype(np.float64))
        max_abs = float(np.max(error, initial=0))
        # FP32's minimum normal value keeps the diagnostic finite even for a
        # zero reference and the largest finite FP32 observed output.
        relative = error / np.maximum(np.abs(expected.astype(np.float64)), np.finfo(np.float32).tiny)
        report[name] = {"max_abs_error": max_abs,
                        "max_relative_error": float(np.max(relative, initial=0)),
                        "passed": bool(np.allclose(observed, expected, atol=atol, rtol=rtol)
                                       and (strict_max_abs is None or max_abs < strict_max_abs))}
    return {"passed": all(item["passed"] for item in report.values()), "outputs": report,
            "atol": atol, "rtol": rtol, "strict_max_abs": strict_max_abs}


def compare_files(reference_path, actual_path, **kwargs):
    import numpy as np

    with np.load(reference_path, allow_pickle=False) as reference, np.load(actual_path, allow_pickle=False) as actual:
        return compare_outputs(dict(reference), dict(actual), **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--actual", required=True)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--strict-max-abs", type=float)
    args = parser.parse_args()
    report = compare_files(args.reference, args.actual, atol=args.atol, rtol=args.rtol,
                           strict_max_abs=args.strict_max_abs)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
