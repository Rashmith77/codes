"""Visualizations for unified numerical robustness analysis."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _prepare(metrics):
    if not metrics:
        raise ValueError("metrics must not be empty")

    labels = [f"{item.source}\n{item.method}" for item in metrics]
    return labels


def _save_bar_plot(labels, values, title, ylabel, output_path, *, log_scale=False):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(13, 7))
    positions = np.arange(len(labels))

    ax.barh(positions, values)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.set_xlabel(ylabel)
    ax.grid(axis="x", alpha=0.3)

    if log_scale:
        ax.set_xscale("log")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return output_path


def plot_robustness_success_png(metrics, output_path):
    """Plot success rates for all methods."""
    labels = _prepare(metrics)
    values = [item.success_rate * 100 for item in metrics]

    return _save_bar_plot(
        labels,
        values,
        "Numerical Robustness — Success Rate",
        "Success rate (%)",
        output_path,
    )


def plot_robustness_evaluations_png(metrics, output_path):
    """Plot average function evaluations for all methods."""
    labels = _prepare(metrics)
    values = [item.average_function_evaluations for item in metrics]

    return _save_bar_plot(
        labels,
        values,
        "Numerical Robustness — Function Evaluation Cost",
        "Average function evaluations",
        output_path,
    )


def plot_robustness_iterations_png(metrics, output_path):
    """Plot average iterations for methods with available iteration counts."""
    available = [
        item for item in metrics
        if item.average_iterations is not None
    ]
    labels = _prepare(available)
    values = [item.average_iterations for item in available]

    return _save_bar_plot(
        labels,
        values,
        "Numerical Robustness — Average Iterations",
        "Average iterations",
        output_path,
    )


def plot_robustness_accuracy_png(metrics, output_path):
    """Plot worst-case absolute root error using a logarithmic scale."""
    labels = _prepare(metrics)
    values = [
        max(item.worst_absolute_error or 0.0, 1e-16)
        for item in metrics
    ]

    return _save_bar_plot(
        labels,
        values,
        "Numerical Robustness — Worst-Case Root Error",
        "Worst absolute root error",
        output_path,
        log_scale=True,
    )
