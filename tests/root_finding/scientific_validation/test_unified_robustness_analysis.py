"""Tests for unified robustness metrics."""

import pytest

from src.root_finding.scientific_validation.unified_robustness_comparison import (
    run_unified_robustness_comparison,
)
from src.root_finding.scientific_validation.unified_robustness_analysis import (
    UnifiedRobustnessMetrics,
    analyze_unified_robustness,
)


@pytest.fixture(scope="module")
def metrics():
    runs = run_unified_robustness_comparison()
    return analyze_unified_robustness(runs)


def test_returns_fourteen_method_summaries(metrics):
    assert len(metrics) == 14


def test_each_method_has_eight_benchmarks(metrics):
    assert all(item.benchmark_count == 8 for item in metrics)


def test_metrics_use_expected_dataclass(metrics):
    assert all(
        isinstance(item, UnifiedRobustnessMetrics)
        for item in metrics
    )


def test_all_methods_have_valid_rates(metrics):
    for item in metrics:
        assert 0 <= item.convergence_rate <= 1
        assert 0 <= item.accuracy_validation_rate <= 1
        assert 0 <= item.success_rate <= 1
        assert 0 <= item.failure_rate <= 1
        assert item.success_rate + item.failure_rate == pytest.approx(1)


def test_regula_falsi_failures_are_identified(metrics):
    for item in metrics:
        if "Regula Falsi" in item.method:
            assert item.passed_count == 6
            assert item.failed_count == 2
            assert item.success_rate == pytest.approx(0.75)
            assert item.stagnation_count == 1
            assert item.iteration_limit_count == 1


def test_other_methods_pass_all_cases(metrics):
    for item in metrics:
        if "Regula Falsi" not in item.method:
            assert item.passed_count == 8
            assert item.success_rate == pytest.approx(1.0)


def test_scipy_fixed_point_iteration_samples_are_unavailable(metrics):
    fixed_point = next(
        item for item in metrics
        if item.source == "SciPy/Reference"
        and item.method == "Fixed-Point (SciPy)"
    )
    assert fixed_point.iteration_samples == 0
    assert fixed_point.average_iterations is None
    assert fixed_point.average_function_evaluations > 0


def test_project_fixed_point_has_iteration_samples(metrics):
    fixed_point = next(
        item for item in metrics
        if item.source == "Project"
        and item.method == "Fixed-Point"
    )
    assert fixed_point.iteration_samples == 8
    assert fixed_point.average_iterations is not None


def test_average_evaluations_are_nonnegative(metrics):
    for item in metrics:
        assert item.average_function_evaluations >= 0
        assert item.average_derivative_evaluations >= 0
