"""Tests for scientific benchmark visualizations."""

import matplotlib
matplotlib.use("Agg")

import pytest

from src.root_finding.scientific_validation.benchmark_runner import (
    run_all_benchmarks,
)
from src.visualization.benchmark_plots import (
    plot_benchmark_iterations_png,
    plot_benchmark_evaluations_png,
    plot_benchmark_accuracy_png,
    plot_benchmark_efficiency_png,
    plot_benchmark_convergence_png,
)


@pytest.fixture
def benchmark_runs():
    return run_all_benchmarks()


@pytest.mark.parametrize(
    "plot_function",
    [
        plot_benchmark_iterations_png,
        plot_benchmark_evaluations_png,
        plot_benchmark_accuracy_png,
        plot_benchmark_efficiency_png,
        plot_benchmark_convergence_png,
    ],
)
def test_benchmark_visualizations(plot_function, benchmark_runs, tmp_path):
    output = tmp_path / "benchmark_plot"

    result = plot_function(
        benchmark_runs,
        output_path=output,
    )

    assert result.exists()
    assert result.suffix == ".png"
    assert result.stat().st_size > 0


def test_visualizations_create_nested_output_directory(
    benchmark_runs, tmp_path
):
    output = tmp_path / "nested" / "figures" / "iterations.png"

    result = plot_benchmark_iterations_png(
        benchmark_runs,
        output_path=output,
    )

    assert result.exists()


def test_visualizations_reject_empty_runs(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        plot_benchmark_iterations_png(
            (),
            output_path=tmp_path / "invalid.png",
        )


def test_visualizations_reject_invalid_run_objects(tmp_path):
    with pytest.raises(TypeError, match="BenchmarkRun-like"):
        plot_benchmark_iterations_png(
            (object(),),
            output_path=tmp_path / "invalid.png",
        )


def test_convergence_plot_rejects_empty_history_data(tmp_path):
    from dataclasses import replace

    runs = run_all_benchmarks()
    modified = tuple(
        replace(
            run,
            method_results=tuple(
                replace(result, history=())
                for result in run.method_results
            ),
        )
        for run in runs
    )

    with pytest.raises(ValueError, match="No valid convergence"):
        plot_benchmark_convergence_png(
            modified,
            output_path=tmp_path / "invalid.png",
        )
