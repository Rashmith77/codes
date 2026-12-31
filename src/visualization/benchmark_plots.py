"""Static visualizations for scientific root-finding benchmarks."""

from pathlib import Path
import math

import matplotlib.pyplot as plt

from src.root_finding.scientific_validation.benchmark_reporting import (
    analyze_benchmark_efficiency,
)
from src.root_finding.scientific_validation.benchmarks import get_benchmark


def _validate_runs(benchmark_runs):
    """Validate benchmark-run inputs."""

    runs = tuple(benchmark_runs)

    if not runs:
        raise ValueError("benchmark_runs must not be empty.")

    for run in runs:
        required = (
            "benchmark_id",
            "benchmark_name",
            "reference_root",
            "method_results",
        )
        if not all(hasattr(run, field) for field in required):
            raise TypeError("Each item must be a BenchmarkRun-like object.")

    return runs


def _save_figure(fig, output_path):
    """Save and close a PNG figure."""

    destination = Path(output_path)

    if destination.suffix.lower() != ".png":
        destination = destination.with_name(destination.name + ".png")

    destination.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        destination,
        format="png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return destination


def _benchmark_labels(runs):
    """Build readable benchmark labels."""

    return [
        run.benchmark_id.replace("_", " ").title()
        for run in runs
    ]


def _method_names(runs):
    """Return method names in their first-seen order."""

    names = []

    for run in runs:
        for result in run.method_results:
            if result.method not in names:
                names.append(result.method)

    return names


def plot_benchmark_iterations_png(
    benchmark_runs,
    output_path="results/scientific_validation/figures/iterations.png",
):
    """Compare iteration counts across benchmarks and methods."""

    runs = _validate_runs(benchmark_runs)
    methods = _method_names(runs)

    if not methods:
        raise ValueError("Benchmark runs contain no method results.")

    positions = list(range(len(runs)))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, method in enumerate(methods):
        values = []

        for run in runs:
            result = next(
                (item for item in run.method_results
                 if item.method == method),
                None,
            )
            values.append(
                result.iterations if result is not None else 0
            )

        offsets = [
            position - 0.4 + width / 2 + index * width
            for position in positions
        ]

        ax.bar(offsets, values, width=width, label=method)

    ax.set_xticks(positions)
    ax.set_xticklabels(_benchmark_labels(runs))
    ax.set_ylabel("Iterations")
    ax.set_title("Root-Finding Iteration Comparison")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_benchmark_evaluations_png(
    benchmark_runs,
    output_path="results/scientific_validation/figures/evaluations.png",
):
    """Compare function evaluation counts across benchmarks."""

    runs = _validate_runs(benchmark_runs)
    methods = _method_names(runs)

    if not methods:
        raise ValueError("Benchmark runs contain no method results.")

    positions = list(range(len(runs)))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, method in enumerate(methods):
        values = []

        for run in runs:
            result = next(
                (item for item in run.method_results
                 if item.method == method),
                None,
            )
            values.append(
                result.function_evaluations if result is not None else 0
            )

        offsets = [
            position - 0.4 + width / 2 + index * width
            for position in positions
        ]

        ax.bar(offsets, values, width=width, label=method)

    ax.set_xticks(positions)
    ax.set_xticklabels(_benchmark_labels(runs))
    ax.set_ylabel("Function evaluations")
    ax.set_title("Root-Finding Function Evaluation Comparison")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_benchmark_accuracy_png(
    benchmark_runs,
    output_path="results/scientific_validation/figures/accuracy.png",
):
    """Compare absolute root errors across benchmark methods."""

    runs = _validate_runs(benchmark_runs)
    methods = _method_names(runs)

    if not methods:
        raise ValueError("Benchmark runs contain no method results.")

    positions = list(range(len(runs)))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, method in enumerate(methods):
        values = []

        for run in runs:
            result = next(
                (item for item in run.method_results
                 if item.method == method),
                None,
            )

            error = (
                result.absolute_error
                if result is not None and result.absolute_error is not None
                else float("nan")
            )
            values.append(error)

        offsets = [
            position - 0.4 + width / 2 + index * width
            for position in positions
        ]

        ax.bar(offsets, values, width=width, label=method)

    ax.set_xticks(positions)
    ax.set_xticklabels(_benchmark_labels(runs))
    ax.set_ylabel("Absolute root error")
    ax.set_title("Root-Finding Accuracy Comparison")
    ax.set_yscale("log")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_benchmark_efficiency_png(
    benchmark_runs,
    output_path="results/scientific_validation/figures/efficiency.png",
):
    """Display the most efficient passing method per benchmark."""

    runs = _validate_runs(benchmark_runs)
    summaries = analyze_benchmark_efficiency(runs)

    labels = [
        item.benchmark_id.replace("_", " ").title()
        for item in summaries
    ]

    methods = [
        item.best_method if item.best_method is not None else "No passing method"
        for item in summaries
    ]

    evaluations = [
        item.function_evaluations
        if item.function_evaluations is not None
        else 0
        for item in summaries
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(labels, evaluations)

    for bar, method in zip(bars, methods):
        ax.annotate(
            method,
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=15,
        )

    ax.set_ylabel("Function evaluations")
    ax.set_title("Most Efficient Passing Method per Benchmark")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    return _save_figure(fig, output_path)


def plot_benchmark_convergence_png(
    benchmark_runs,
    output_path="results/scientific_validation/figures/convergence.png",
):
    """Compare solver error estimates over successive iterations."""

    runs = _validate_runs(benchmark_runs)

    fig, ax = plt.subplots(figsize=(11, 7))
    plotted = 0

    for run in runs:
        for result in run.method_results:
            iterations = []
            errors = []

            for record in result.history:
                iteration = getattr(record, "iteration", None)

                error = getattr(record, "error_bound", None)
                if error is None:
                    error = getattr(record, "error_estimate", None)

                if (
                    isinstance(iteration, int)
                    and not isinstance(iteration, bool)
                    and isinstance(error, (int, float))
                    and not isinstance(error, bool)
                    and math.isfinite(error)
                    and error > 0
                ):
                    iterations.append(iteration)
                    errors.append(abs(error))

            if errors:
                ax.semilogy(
                    iterations,
                    errors,
                    marker=".",
                    markersize=3,
                    label=f"{run.benchmark_id}: {result.method}",
                )
                plotted += 1

    if not plotted:
        plt.close(fig)
        raise ValueError("No valid convergence history data available.")

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error estimate")
    ax.set_title("Scientific Benchmark Convergence Histories")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()

    return _save_figure(fig, output_path)
