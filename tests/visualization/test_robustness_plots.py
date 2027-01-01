from dataclasses import replace

import pytest

from src.root_finding.scientific_validation.unified_robustness_comparison import (
    run_unified_robustness_comparison,
)
from src.root_finding.scientific_validation.unified_robustness_analysis import (
    analyze_unified_robustness,
)
from src.visualization.robustness_plots import (
    plot_robustness_accuracy_png,
    plot_robustness_evaluations_png,
    plot_robustness_iterations_png,
    plot_robustness_success_png,
)


@pytest.fixture(scope="module")
def metrics():
    runs = run_unified_robustness_comparison()
    return analyze_unified_robustness(runs)


def test_success_plot_creates_file(metrics, tmp_path):
    path = plot_robustness_success_png(
        metrics, tmp_path / "success.png"
    )
    assert path.exists()
    assert path.stat().st_size > 0


def test_evaluations_plot_creates_file(metrics, tmp_path):
    path = plot_robustness_evaluations_png(
        metrics, tmp_path / "evaluations.png"
    )
    assert path.exists()
    assert path.stat().st_size > 0


def test_iterations_plot_creates_file(metrics, tmp_path):
    path = plot_robustness_iterations_png(
        metrics, tmp_path / "iterations.png"
    )
    assert path.exists()
    assert path.stat().st_size > 0


def test_accuracy_plot_creates_file(metrics, tmp_path):
    path = plot_robustness_accuracy_png(
        metrics, tmp_path / "accuracy.png"
    )
    assert path.exists()
    assert path.stat().st_size > 0


def test_empty_metrics_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        plot_robustness_success_png(
            [], tmp_path / "empty.png"
        )
