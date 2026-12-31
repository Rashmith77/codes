"""Tests for interactive scientific benchmark visualizations."""

from dataclasses import replace

import pytest

from src.root_finding.scientific_validation import run_all_benchmarks
from src.visualization.benchmark_interactive import (
    plot_benchmark_iterations_html,
    plot_benchmark_evaluations_html,
    plot_benchmark_accuracy_html,
    plot_benchmark_efficiency_html,
    plot_benchmark_convergence_html,
)


@pytest.fixture
def benchmark_runs():
    return run_all_benchmarks()


PLOT_FUNCTIONS = [
    plot_benchmark_iterations_html,
    plot_benchmark_evaluations_html,
    plot_benchmark_accuracy_html,
    plot_benchmark_efficiency_html,
    plot_benchmark_convergence_html,
]


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_interactive_plot_generates_html(
    plot_function,
    benchmark_runs,
    tmp_path,
):
    output_path = tmp_path / "interactive_plot.html"

    result = plot_function(benchmark_runs, output_path)

    assert result.exists()
    assert result.suffix == ".html"
    assert result.stat().st_size > 1000

    content = result.read_text(encoding="utf-8")
    assert "plotly" in content.lower()
    assert "<html" in content.lower()


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_interactive_plot_rejects_empty_runs(
    plot_function,
    tmp_path,
):
    with pytest.raises(ValueError, match="must not be empty"):
        plot_function([], tmp_path / "empty.html")


@pytest.mark.parametrize("plot_function", PLOT_FUNCTIONS)
def test_interactive_plot_rejects_invalid_run(
    plot_function,
    tmp_path,
):
    with pytest.raises(TypeError, match="BenchmarkRun-like"):
        plot_function([object()], tmp_path / "invalid.html")


def test_convergence_plot_rejects_empty_histories(
    benchmark_runs,
    tmp_path,
):
    runs_without_history = tuple(
        replace(
            run,
            method_results=tuple(
                replace(result, history=())
                for result in run.method_results
            ),
        )
        for run in benchmark_runs
    )

    with pytest.raises(
        ValueError,
        match="No valid convergence history",
    ):
        plot_benchmark_convergence_html(
            runs_without_history,
            tmp_path / "empty_convergence.html",
        )


def test_accuracy_plot_preserves_exact_zero_errors(
    benchmark_runs,
    tmp_path,
):
    output_path = tmp_path / "accuracy.html"

    plot_benchmark_accuracy_html(
        benchmark_runs,
        output_path,
    )

    content = output_path.read_text(encoding="utf-8")

    # The interactive chart should retain the true error in hover data,
    # even when a small display floor is used for its logarithmic axis.
    assert "1e-16" in content
