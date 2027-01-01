"""Tests for aggregated numerical robustness metrics."""

import pytest

from src.root_finding.scientific_validation.robustness_analysis import (
    analyze_robustness,
)
from src.root_finding.scientific_validation.robustness_runner import (
    run_all_robustness_benchmarks,
)


@pytest.fixture(scope="module")
def robustness_metrics():
    runs = run_all_robustness_benchmarks()
    return analyze_robustness(runs)


def test_analysis_returns_seven_method_summaries(robustness_metrics):
    assert len(robustness_metrics) == 7
    assert len({item.method for item in robustness_metrics}) == 7


def test_each_method_has_eight_benchmark_observations(robustness_metrics):
    for item in robustness_metrics:
        assert item.benchmark_count == 8


def test_regula_falsi_failure_metrics_are_correct(robustness_metrics):
    result = next(
        item for item in robustness_metrics
        if item.method == "Regula Falsi"
    )

    assert result.passed_count == 6
    assert result.failed_count == 2
    assert result.success_rate == pytest.approx(0.75)
    assert result.failure_rate == pytest.approx(0.25)
    assert result.converged_count == 6
    assert result.accuracy_validated_count == 7
    assert result.stagnation_count == 1
    assert result.iteration_limit_count == 1


def test_other_methods_pass_all_benchmarks(robustness_metrics):
    for item in robustness_metrics:
        if item.method != "Regula Falsi":
            assert item.passed_count == 8
            assert item.success_rate == 1.0
            assert item.failure_rate == 0.0


def test_metrics_include_numerical_stability_information(
    robustness_metrics,
):
    for item in robustness_metrics:
        assert item.average_iterations is not None
        assert item.average_function_evaluations is not None
        assert item.average_absolute_error is not None
        assert item.worst_absolute_error is not None
        assert item.root_error_std is not None
        assert item.average_normalized_residual is not None


def test_empty_input_returns_empty_summary():
    assert analyze_robustness(()) == ()


def test_rates_are_bounded_between_zero_and_one(robustness_metrics):
    for item in robustness_metrics:
        assert 0.0 <= item.convergence_rate <= 1.0
        assert 0.0 <= item.accuracy_validation_rate <= 1.0
        assert 0.0 <= item.success_rate <= 1.0
        assert 0.0 <= item.failure_rate <= 1.0
        assert item.success_rate + item.failure_rate == pytest.approx(1.0)
