import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np


def _json_default(value):
    """Convert NumPy scalar values into native Python values."""
    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


def export_unified_json(benchmark_runs, output_path):
    """Export unified project and SciPy benchmark results to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(run) for run in benchmark_runs]

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
            default=_json_default,
        )

    return output_path


def export_unified_csv(benchmark_runs, output_path):
    """Export one row per benchmark and method to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "benchmark_id",
        "benchmark_name",
        "reference_root",
        "source",
        "method",
        "root",
        "absolute_error",
        "absolute_residual",
        "iterations",
        "function_evaluations",
        "derivative_evaluations",
        "converged",
        "status",
        "passed",
        "error",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for run in benchmark_runs:
            for result in run.method_results:
                writer.writerow({
                    "benchmark_id": run.benchmark_id,
                    "benchmark_name": run.benchmark_name,
                    "reference_root": run.reference_root,
                    **asdict(result),
                })

    return output_path
