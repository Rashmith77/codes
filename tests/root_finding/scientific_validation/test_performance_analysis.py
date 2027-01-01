from src.root_finding.scientific_validation.unified_comparison import (
    run_unified_comparison,
)
from src.root_finding.scientific_validation.performance_analysis import (
    analyze_unified_performance,
)


def test_performance_analysis_returns_fourteen_methods():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    assert len(summaries) == 14


def test_each_method_has_five_benchmark_results():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    assert all(summary.benchmark_count == 5 for summary in summaries)


def test_each_method_has_valid_success_rate():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    for summary in summaries:
        assert 0.0 <= summary.success_rate <= 1.0
        assert summary.passed_count == 5
        assert summary.success_rate == 1.0


def test_average_iteration_counts_are_available():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    for summary in summaries:
        if summary.source == "scipy" and summary.method == "Fixed-Point (SciPy)":
            assert summary.average_iterations is None
            assert summary.iteration_samples == 0
        else:
            assert summary.average_iterations is not None
            assert summary.iteration_samples == 5


def test_evaluation_metrics_are_non_negative():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    for summary in summaries:
        assert summary.average_function_evaluations >= 0
        assert summary.average_derivative_evaluations >= 0


def test_accuracy_metrics_are_available():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    for summary in summaries:
        assert summary.average_absolute_error is not None
        assert summary.average_absolute_residual is not None
        assert summary.average_absolute_error >= 0
        assert summary.average_absolute_residual >= 0


def test_project_and_scipy_are_separated():
    runs = run_unified_comparison()

    summaries = analyze_unified_performance(runs)

    sources = {summary.source for summary in summaries}

    assert sources == {"project", "scipy"}


def test_empty_input_returns_empty_tuple():
    summaries = analyze_unified_performance(())

    assert summaries == ()
