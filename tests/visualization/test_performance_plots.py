from src.root_finding.scientific_validation.unified_comparison import (
    run_unified_comparison,
)
from src.root_finding.scientific_validation.performance_analysis import (
    analyze_unified_performance,
)
from src.visualization.performance_plots import (
    plot_performance_success_png,
    plot_performance_evaluations_png,
    plot_performance_iterations_png,
    plot_performance_accuracy_png,
)


def test_performance_success_plot(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "success.png"

    returned = plot_performance_success_png(summaries, output)

    assert returned == output
    assert output.exists()
    assert output.stat().st_size > 0


def test_performance_evaluations_plot(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "evaluations.png"

    returned = plot_performance_evaluations_png(summaries, output)

    assert returned == output
    assert output.exists()
    assert output.stat().st_size > 0


def test_performance_iterations_plot(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "iterations.png"

    returned = plot_performance_iterations_png(summaries, output)

    assert returned == output
    assert output.exists()
    assert output.stat().st_size > 0


def test_performance_accuracy_plot(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "accuracy.png"

    returned = plot_performance_accuracy_png(summaries, output)

    assert returned == output
    assert output.exists()
    assert output.stat().st_size > 0
