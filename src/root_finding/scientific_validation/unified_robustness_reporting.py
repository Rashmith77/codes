"""Export unified numerical robustness analysis results."""

import csv
import json
from dataclasses import asdict
from pathlib import Path


def export_robustness_json(metrics, output_path):
    """Export robustness metrics to structured JSON."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "analysis": "Unified Numerical Robustness Analysis",
        "method_count": len(metrics),
        "benchmark_count": (
            metrics[0].benchmark_count if metrics else 0
        ),
        "results": [asdict(item) for item in metrics],
    }

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=4, allow_nan=False)

    return output_path


def export_robustness_csv(metrics, output_path):
    """Export robustness metrics to a tabular CSV file."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fields = list(metrics[0].__dataclass_fields__) if metrics else [
        "source",
        "method",
        "benchmark_count",
        "converged_count",
        "accuracy_validated_count",
        "passed_count",
        "failed_count",
        "convergence_rate",
        "accuracy_validation_rate",
        "success_rate",
        "failure_rate",
        "average_iterations",
        "iteration_samples",
        "average_function_evaluations",
        "average_derivative_evaluations",
        "average_absolute_error",
        "worst_absolute_error",
        "average_absolute_residual",
        "worst_absolute_residual",
        "average_normalized_residual",
        "worst_normalized_residual",
        "root_error_std",
        "stagnation_count",
        "iteration_limit_count",
        "execution_error_count",
    ]

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for item in metrics:
            writer.writerow(asdict(item))

    return output_path
