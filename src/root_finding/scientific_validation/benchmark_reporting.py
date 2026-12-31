"""Export and compare scientific root-finding benchmark results."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkEfficiency:
    """Efficiency summary for one benchmark."""

    benchmark_id: str
    benchmark_name: str
    best_method: str | None
    function_evaluations: int | None
    iterations: int | None
    passing_methods: int
    total_methods: int


def _validate_runs(benchmark_runs):
    """Validate a collection of benchmark runs."""

    runs = tuple(benchmark_runs)

    if not runs:
        raise ValueError("benchmark_runs must not be empty.")

    for run in runs:
        required_attributes = (
            "benchmark_id",
            "benchmark_name",
            "reference_root",
            "method_results",
            "all_passed",
        )

        if not all(hasattr(run, field) for field in required_attributes):
            raise TypeError("Each item must be a BenchmarkRun-like object.")

    return runs


def export_benchmark_json(benchmark_runs, output_path):
    """Export complete benchmark results, including solver histories."""

    runs = _validate_runs(benchmark_runs)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    data = [asdict(run) for run in runs]

    with destination.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, allow_nan=False)

    return destination


def export_benchmark_csv(benchmark_runs, output_path):
    """Export one standardized CSV row per benchmark method."""

    runs = _validate_runs(benchmark_runs)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "benchmark_id",
        "benchmark_name",
        "reference_root",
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

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for run in runs:
            for result in run.method_results:
                row = {
                    "benchmark_id": run.benchmark_id,
                    "benchmark_name": run.benchmark_name,
                    "reference_root": run.reference_root,
                }

                row.update({
                    field: getattr(result, field)
                    for field in fieldnames
                    if hasattr(result, field)
                })

                writer.writerow(row)

    return destination


def analyze_benchmark_efficiency(benchmark_runs):
    """Identify the most efficient passing method for each benchmark.

    Methods are ranked by function evaluations, then iterations.
    Failed methods are excluded from the efficiency ranking.
    """

    runs = _validate_runs(benchmark_runs)
    summaries = []

    for run in runs:
        passing = [
            result
            for result in run.method_results
            if result.passed
        ]

        best = min(
            passing,
            key=lambda result: (
                result.function_evaluations,
                result.iterations,
            ),
            default=None,
        )

        summaries.append(
            BenchmarkEfficiency(
                benchmark_id=run.benchmark_id,
                benchmark_name=run.benchmark_name,
                best_method=best.method if best else None,
                function_evaluations=(
                    best.function_evaluations if best else None
                ),
                iterations=best.iterations if best else None,
                passing_methods=len(passing),
                total_methods=len(run.method_results),
            )
        )

    return tuple(summaries)


def export_efficiency_csv(benchmark_runs, output_path):
    """Export the efficiency analysis to CSV."""

    summaries = analyze_benchmark_efficiency(benchmark_runs)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(BenchmarkEfficiency.__dataclass_fields__)

    with destination.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for summary in summaries:
            writer.writerow(asdict(summary))

    return destination
