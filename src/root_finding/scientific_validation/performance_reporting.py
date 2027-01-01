import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def export_performance_json(summaries, output_path):
    """Export aggregate method performance to JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(summary) for summary in summaries]

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False,
            default=_json_default,
        )

    return output_path


def export_performance_csv(summaries, output_path):
    """Export aggregate method performance to CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not summaries:
        fieldnames = list(asdict_placeholder())
    else:
        fieldnames = list(asdict(summaries[0]))

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for summary in summaries:
            writer.writerow(asdict(summary))

    return output_path


def asdict_placeholder():
    """Return the performance CSV schema for empty exports."""
    return {
        "source": None,
        "method": None,
        "benchmark_count": None,
        "passed_count": None,
        "success_rate": None,
        "average_iterations": None,
        "iteration_samples": None,
        "average_function_evaluations": None,
        "average_derivative_evaluations": None,
        "average_absolute_error": None,
        "average_absolute_residual": None,
    }
