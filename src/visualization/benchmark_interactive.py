"""Interactive Plotly visualizations for scientific root-finding benchmarks."""

from pathlib import Path
import math

import plotly.graph_objects as go

from src.root_finding.scientific_validation.benchmark_reporting import (
    analyze_benchmark_efficiency,
)
from src.visualization.benchmark_plots import (
    _validate_runs,
    _method_names,
    _benchmark_labels,
)


def _save_html(fig, output_path):
    """Save an interactive Plotly figure as standalone HTML."""

    destination = Path(output_path)

    if destination.suffix.lower() != ".html":
        destination = destination.with_name(destination.name + ".html")

    destination.parent.mkdir(parents=True, exist_ok=True)

    fig.write_html(
        str(destination),
        include_plotlyjs=True,
        full_html=True,
    )

    return destination


def _comparison_plot(
    benchmark_runs,
    metric,
    title,
    y_label,
    output_path,
):
    """Build an interactive grouped bar chart."""

    runs = _validate_runs(benchmark_runs)
    methods = _method_names(runs)

    if not methods:
        raise ValueError("Benchmark runs contain no method results.")

    labels = _benchmark_labels(runs)
    fig = go.Figure()

    for method in methods:
        values = []

        for run in runs:
            result = next(
                (
                    item for item in run.method_results
                    if item.method == method
                ),
                None,
            )

            value = getattr(result, metric, None) if result else None
            values.append(value)

        fig.add_trace(
            go.Bar(
                name=method,
                x=labels,
                y=values,
                hovertemplate=(
                    "Benchmark: %{x}<br>"
                    f"Method: {method}<br>"
                    f"{y_label}: %{{y}}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Benchmark",
        yaxis_title=y_label,
        barmode="group",
        template="plotly_white",
        hovermode="closest",
        legend_title="Method",
    )

    return _save_html(fig, output_path)


def plot_benchmark_iterations_html(
    benchmark_runs,
    output_path="results/scientific_validation/figures/iterations.html",
):
    """Compare iteration counts interactively."""

    return _comparison_plot(
        benchmark_runs,
        "iterations",
        "Root-Finding Iteration Comparison",
        "Iterations",
        output_path,
    )


def plot_benchmark_evaluations_html(
    benchmark_runs,
    output_path="results/scientific_validation/figures/evaluations.html",
):
    """Compare function evaluation counts interactively."""

    return _comparison_plot(
        benchmark_runs,
        "function_evaluations",
        "Root-Finding Function Evaluation Comparison",
        "Function evaluations",
        output_path,
    )


def plot_benchmark_accuracy_html(
    benchmark_runs,
    output_path="results/scientific_validation/figures/accuracy.html",
):
    """Compare absolute root errors interactively."""

    runs = _validate_runs(benchmark_runs)
    methods = _method_names(runs)

    if not methods:
        raise ValueError("Benchmark runs contain no method results.")

    labels = _benchmark_labels(runs)
    fig = go.Figure()

    # Logarithmic axes cannot display exact zero. Use a small display
    # floor while preserving the actual value in the hover information.
    display_floor = 1e-16

    for method in methods:
        actual_errors = []
        display_errors = []

        for run in runs:
            result = next(
                (
                    item for item in run.method_results
                    if item.method == method
                ),
                None,
            )

            error = (
                result.absolute_error
                if result is not None
                else None
            )

            if (
                isinstance(error, (int, float))
                and not isinstance(error, bool)
                and math.isfinite(error)
                and error >= 0
            ):
                actual_errors.append(error)
                display_errors.append(max(error, display_floor))
            else:
                actual_errors.append(None)
                display_errors.append(None)

        fig.add_trace(
            go.Bar(
                name=method,
                x=labels,
                y=display_errors,
                customdata=actual_errors,
                hovertemplate=(
                    "Benchmark: %{x}<br>"
                    f"Method: {method}<br>"
                    "Absolute error: %{customdata:.6g}<br>"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Root-Finding Accuracy Comparison",
        xaxis_title="Benchmark",
        yaxis_title="Absolute root error (log scale)",
        yaxis_type="log",
        barmode="group",
        template="plotly_white",
        hovermode="closest",
        legend_title="Method",
        annotations=[
            dict(
                text="Exact zero errors are displayed at a 1e-16 floor; hover shows the actual value.",
                xref="paper",
                yref="paper",
                x=0,
                y=-0.2,
                showarrow=False,
                xanchor="left",
            )
        ],
    )

    return _save_html(fig, output_path)


def plot_benchmark_efficiency_html(
    benchmark_runs,
    output_path="results/scientific_validation/figures/efficiency.html",
):
    """Show the most efficient passing method per benchmark."""

    runs = _validate_runs(benchmark_runs)
    summaries = analyze_benchmark_efficiency(runs)

    labels = [
        item.benchmark_id.replace("_", " ").title()
        for item in summaries
    ]

    methods = [
        item.best_method if item.best_method is not None
        else "No passing method"
        for item in summaries
    ]

    evaluations = [
        item.function_evaluations
        if item.function_evaluations is not None
        else 0
        for item in summaries
    ]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=evaluations,
            text=methods,
            textposition="outside",
            customdata=methods,
            hovertemplate=(
                "Benchmark: %{x}<br>"
                "Best method: %{customdata}<br>"
                "Function evaluations: %{y}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="Most Efficient Passing Method per Benchmark",
        xaxis_title="Benchmark",
        yaxis_title="Function evaluations",
        template="plotly_white",
        hovermode="closest",
    )

    return _save_html(fig, output_path)


def plot_benchmark_convergence_html(
    benchmark_runs,
    output_path="results/scientific_validation/figures/convergence.html",
):
    """Compare solver error estimates over successive iterations."""

    runs = _validate_runs(benchmark_runs)
    fig = go.Figure()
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
                fig.add_trace(
                    go.Scatter(
                        x=iterations,
                        y=errors,
                        mode="lines+markers",
                        name=f"{run.benchmark_id}: {result.method}",
                        hovertemplate=(
                            "Iteration: %{x}<br>"
                            "Error estimate: %{y:.6g}"
                            "<extra>%{fullData.name}</extra>"
                        ),
                    )
                )
                plotted += 1

    if not plotted:
        raise ValueError("No valid convergence history data available.")

    fig.update_layout(
        title="Scientific Benchmark Convergence Histories",
        xaxis_title="Iteration",
        yaxis_title="Error estimate",
        yaxis_type="log",
        template="plotly_white",
        hovermode="closest",
        legend_title="Benchmark and method",
    )

    return _save_html(fig, output_path)
