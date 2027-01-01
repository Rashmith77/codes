from pathlib import Path

import matplotlib.pyplot as plt


def _labels(summaries):
    return [
        f"{item.method} [{item.source}]"
        for item in summaries
    ]


def _save_figure(fig, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_performance_success_png(summaries, output_path):
    """Plot benchmark success rates for each method."""
    labels = _labels(summaries)
    values = [item.success_rate * 100 for item in summaries]

    fig, ax = plt.subplots(figsize=(11, 7))
    positions = range(len(labels))

    ax.barh(list(positions), values)
    ax.set_yticks(list(positions), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Success rate (%)")
    ax.set_title("Root-Finding Method Success Rates")
    ax.grid(axis="x", alpha=0.3)

    return _save_figure(fig, output_path)


def plot_performance_evaluations_png(summaries, output_path):
    """Plot average function evaluations for each method."""
    labels = _labels(summaries)
    values = [
        item.average_function_evaluations
        for item in summaries
    ]

    fig, ax = plt.subplots(figsize=(11, 7))
    positions = range(len(labels))

    ax.barh(list(positions), values)
    ax.set_yticks(list(positions), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Average function evaluations")
    ax.set_title("Average Function Evaluations by Method")
    ax.grid(axis="x", alpha=0.3)

    return _save_figure(fig, output_path)


def plot_performance_iterations_png(summaries, output_path):
    """Plot average iterations where iteration counts are available."""
    available = [
        item for item in summaries
        if item.average_iterations is not None
    ]

    labels = _labels(available)
    values = [item.average_iterations for item in available]

    fig, ax = plt.subplots(figsize=(11, 7))
    positions = range(len(labels))

    ax.barh(list(positions), values)
    ax.set_yticks(list(positions), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Average iterations")
    ax.set_title("Average Iterations by Method")
    ax.grid(axis="x", alpha=0.3)

    return _save_figure(fig, output_path)


def plot_performance_accuracy_png(summaries, output_path):
    """Plot average root error and residual on a logarithmic axis."""
    labels = _labels(summaries)

    error_floor = 1e-16
    errors = [
        max(item.average_absolute_error, error_floor)
        if item.average_absolute_error is not None else float("nan")
        for item in summaries
    ]
    residuals = [
        max(item.average_absolute_residual, error_floor)
        if item.average_absolute_residual is not None else float("nan")
        for item in summaries
    ]

    fig, ax = plt.subplots(figsize=(12, 7))
    positions = list(range(len(labels)))
    width = 0.38

    ax.barh(
        [position - width / 2 for position in positions],
        errors,
        height=width,
        label="Average absolute root error",
    )
    ax.barh(
        [position + width / 2 for position in positions],
        residuals,
        height=width,
        label="Average absolute residual",
    )

    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Average error (log scale)")
    ax.set_title("Root-Finding Accuracy Comparison")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)

    return _save_figure(fig, output_path)
