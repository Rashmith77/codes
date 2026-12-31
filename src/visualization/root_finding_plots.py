"""
Module: root_finding_plots.py

Project:
    Mathematical Computing Laboratory

Purpose:
    Generate static and interactive visualizations
    for numerical root-finding methods.

Outputs:
    1. PNG scientific visualizations using Matplotlib.
    2. Interactive HTML visualizations using Plotly.
"""

from pathlib import Path
import math

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from src.root_finding.comparison import MethodComparison


def _validate_comparison(comparison):
    """Validate standardized root-finding comparison results."""

    if not isinstance(comparison, dict) or not comparison:
        raise ValueError("comparison must be a non-empty dictionary.")

    for name, item in comparison.items():
        if not isinstance(item, MethodComparison):
            raise TypeError(
                f"Comparison entry '{name}' must be a MethodComparison."
            )

    return comparison


def _history_data(item, f=None):
    """Extract iteration numbers, errors, residuals and estimates."""

    iterations = []
    errors = []
    residuals = []
    estimates = []

    for record in item.result.history:
        iteration = getattr(record, "iteration", None)

        error = getattr(record, "error_bound", None)
        if error is None:
            error = getattr(record, "error_estimate", None)

        estimate = None
        for attribute in (
            "midpoint",
            "next_estimate",
            "estimate",
        ):
            candidate = getattr(record, attribute, None)
            if candidate is not None:
                estimate = candidate
                break

        if estimate is None:
            continue

        if error is not None and math.isfinite(error):
            iterations.append(iteration)
            errors.append(abs(error))
            estimates.append(estimate)

            if f is not None:
                residual = abs(float(f(estimate)))
                if not math.isfinite(residual):
                    raise ValueError(
                        "Function produced a non-finite history residual."
                    )
                residuals.append(residual)

    return iterations, errors, residuals, estimates


def _save_matplotlib_figure(fig, output_path):
    """Save a Matplotlib figure and return its destination."""

    destination = Path(output_path)

    if destination.suffix.lower() != ".png":
        destination = destination.with_name(
            destination.name + ".png"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        destination,
        format="png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return destination


def _save_plotly_figure(fig, output_path):
    """Save a Plotly figure as interactive HTML."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fig.write_html(
        str(destination),
        include_plotlyjs=True,
        full_html=True,
    )

    return destination


def plot_convergence_png(
    comparison,
    output_path="results/root_finding/figures/convergence.png",
):
    """Plot iteration error estimates for all root-finding methods."""

    comparison = _validate_comparison(comparison)

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, item in comparison.items():
        iterations, errors, _, _ = _history_data(item)

        if errors:
            ax.semilogy(
                iterations,
                errors,
                marker="o",
                markersize=3,
                label=name,
            )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Error estimate")
    ax.set_title("Root-Finding Convergence Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_matplotlib_figure(fig, output_path)


def plot_convergence_html(
    comparison,
    output_path="results/root_finding/html/convergence.html",
):
    """Generate an interactive convergence comparison."""

    comparison = _validate_comparison(comparison)
    fig = go.Figure()

    for name, item in comparison.items():
        iterations, errors, _, _ = _history_data(item)

        if errors:
            fig.add_trace(
                go.Scatter(
                    x=iterations,
                    y=errors,
                    mode="lines+markers",
                    name=name,
                    hovertemplate=(
                        "Iteration: %{x}<br>"
                        "Error estimate: %{y:.6e}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title="Root-Finding Convergence Comparison",
        xaxis_title="Iteration",
        yaxis_title="Error estimate",
        yaxis_type="log",
        template="plotly_white",
    )

    return _save_plotly_figure(fig, output_path)


def plot_residuals_png(
    comparison,
    f,
    output_path="results/root_finding/figures/residuals.png",
):
    """Plot absolute equation residuals over successive iterations."""

    comparison = _validate_comparison(comparison)

    if not callable(f):
        raise TypeError("f must be callable.")

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, item in comparison.items():
        iterations, _, residuals, _ = _history_data(item, f)

        if residuals:
            ax.semilogy(
                iterations,
                residuals,
                marker="o",
                markersize=3,
                label=name,
            )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Absolute residual |f(x)|")
    ax.set_title("Root-Finding Residual Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_matplotlib_figure(fig, output_path)


def plot_residuals_html(
    comparison,
    f,
    output_path="results/root_finding/html/residuals.html",
):
    """Generate an interactive residual comparison."""

    comparison = _validate_comparison(comparison)

    if not callable(f):
        raise TypeError("f must be callable.")

    fig = go.Figure()

    for name, item in comparison.items():
        iterations, _, residuals, _ = _history_data(item, f)

        if residuals:
            fig.add_trace(
                go.Scatter(
                    x=iterations,
                    y=residuals,
                    mode="lines+markers",
                    name=name,
                    hovertemplate=(
                        "Iteration: %{x}<br>"
                        "Residual: %{y:.6e}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title="Root-Finding Residual Comparison",
        xaxis_title="Iteration",
        yaxis_title="Absolute residual |f(x)|",
        yaxis_type="log",
        template="plotly_white",
    )

    return _save_plotly_figure(fig, output_path)


def plot_method_comparison_png(
    comparison,
    output_path="results/root_finding/figures/method_comparison.png",
):
    """Compare iteration and function evaluation counts."""

    comparison = _validate_comparison(comparison)

    names = list(comparison)
    iterations = [
        comparison[name].iterations for name in names
    ]
    evaluations = [
        comparison[name].function_evaluations for name in names
    ]

    positions = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        positions - width / 2,
        iterations,
        width,
        label="Iterations",
    )
    ax.bar(
        positions + width / 2,
        evaluations,
        width,
        label="Function evaluations",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Root-Finding Computational Cost")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_matplotlib_figure(fig, output_path)


def plot_method_comparison_html(
    comparison,
    output_path="results/root_finding/html/method_comparison.html",
):
    """Generate an interactive computational-cost comparison."""

    comparison = _validate_comparison(comparison)

    names = list(comparison)

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=names,
            y=[comparison[name].iterations for name in names],
            name="Iterations",
        )
    )

    fig.add_trace(
        go.Bar(
            x=names,
            y=[
                comparison[name].function_evaluations
                for name in names
            ],
            name="Function evaluations",
        )
    )

    fig.update_layout(
        title="Root-Finding Computational Cost",
        xaxis_title="Numerical method",
        yaxis_title="Count",
        barmode="group",
        template="plotly_white",
    )

    return _save_plotly_figure(fig, output_path)


def plot_root_approximations_png(
    f,
    comparison,
    interval=(1.0, 2.0),
    output_path="results/root_finding/figures/root_approximations.png",
    num_points=1000,
):
    """Plot the equation and the roots approximated by each method."""

    comparison = _validate_comparison(comparison)

    if not callable(f):
        raise TypeError("f must be callable.")

    if (
        not isinstance(interval, (tuple, list))
        or len(interval) != 2
    ):
        raise ValueError("interval must contain two endpoints.")

    a, b = map(float, interval)

    if not math.isfinite(a) or not math.isfinite(b) or a >= b:
        raise ValueError("interval must contain finite endpoints with a < b.")

    if isinstance(num_points, bool) or not isinstance(num_points, int):
        raise TypeError("num_points must be an integer.")

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    x_values = np.linspace(a, b, num_points)
    y_values = np.array([float(f(x)) for x in x_values])

    if not np.all(np.isfinite(y_values)):
        raise ValueError("Function produced non-finite plotting values.")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(x_values, y_values, label="f(x)")
    ax.axhline(0, linewidth=0.8)

    for name, item in comparison.items():
        if item.converged:
            ax.scatter(
                item.root,
                0,
                s=65,
                label=f"{name}: {item.root:.10g}",
                zorder=3,
            )

    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("Numerical Root Approximations")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    return _save_matplotlib_figure(fig, output_path)


def plot_root_approximations_html(
    f,
    comparison,
    interval=(1.0, 2.0),
    output_path="results/root_finding/html/root_approximations.html",
    num_points=1000,
):
    """Generate an interactive equation and root approximation plot."""

    comparison = _validate_comparison(comparison)

    if not callable(f):
        raise TypeError("f must be callable.")

    if (
        not isinstance(interval, (tuple, list))
        or len(interval) != 2
    ):
        raise ValueError("interval must contain two endpoints.")

    a, b = map(float, interval)

    if not math.isfinite(a) or not math.isfinite(b) or a >= b:
        raise ValueError("interval must contain finite endpoints with a < b.")

    if isinstance(num_points, bool) or not isinstance(num_points, int):
        raise TypeError("num_points must be an integer.")

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    x_values = np.linspace(a, b, num_points)
    y_values = np.array([float(f(x)) for x in x_values])

    if not np.all(np.isfinite(y_values)):
        raise ValueError("Function produced non-finite plotting values.")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name="f(x)",
        )
    )

    fig.add_hline(y=0, line_width=1)

    for name, item in comparison.items():
        if item.converged:
            fig.add_trace(
                go.Scatter(
                    x=[item.root],
                    y=[0],
                    mode="markers",
                    name=name,
                    marker={"size": 10},
                    hovertemplate=(
                        f"{name}<br>"
                        "Root: %{x:.12g}<extra></extra>"
                    ),
                )
            )

    fig.update_layout(
        title="Numerical Root Approximations",
        xaxis_title="x",
        yaxis_title="f(x)",
        template="plotly_white",
    )

    return _save_plotly_figure(fig, output_path)
