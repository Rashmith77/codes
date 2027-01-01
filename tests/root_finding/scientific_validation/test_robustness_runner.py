"""Tests for the numerical robustness experiment runner."""

import pytest

from src.root_finding.scientific_validation.robustness_runner import (
    run_robustness_benchmark,
    run_all_robustness_benchmarks,
)


def test_all_robustness_cases_execute_seven_methods():
    runs = run_all_robustness_benchmarks()

    assert len(runs) == 8
    assert sum(len(run.method_results) for run in runs) == 56

    for run in runs:
        assert len(run.method_results) == 7
        assert len({item.method for item in run.method_results}) == 7


def test_results_contain_numerical_validation_metrics():
    run = run_robustness_benchmark("R03_rapid_exponential")

    for result in run.method_results:
        assert result.root is not None
        assert result.absolute_error is not None
        assert result.absolute_residual is not None
        assert result.normalized_residual is not None
        assert result.function_evaluations >= 0
        assert result.derivative_evaluations >= 0
        assert isinstance(result.history, tuple)


def test_rapid_exponential_case_passes_all_methods():
    run = run_robustness_benchmark("R03_rapid_exponential")

    assert run.all_passed
    assert all(result.passed for result in run.method_results)


def test_regula_falsi_stagnation_is_preserved():
    run = run_robustness_benchmark("R08_oscillatory")

    result = next(
        item for item in run.method_results
        if item.method == "Regula Falsi"
    )

    assert result.status == "floating_point_limit"
    assert result.converged is False
    assert result.passed is False
    assert result.absolute_error <= 1e-8


def test_invalid_validation_tolerance_is_rejected():
    with pytest.raises(ValueError):
        run_robustness_benchmark(
            "R01_multiple_root",
            root_tolerance=0,
        )


def test_unknown_benchmark_is_rejected():
    with pytest.raises(ValueError):
        run_robustness_benchmark("R99_unknown")


def test_oscillatory_stagnation_is_accurate_but_not_converged():
    run = run_robustness_benchmark("R08_oscillatory")

    result = next(
        item for item in run.method_results
        if item.method == "Regula Falsi"
    )

    assert result.accuracy_validated is True
    assert result.converged is False
    assert result.passed is False
    assert result.status == "floating_point_limit"


def test_multiple_root_regula_falsi_is_inaccurate_and_not_converged():
    run = run_robustness_benchmark("R01_multiple_root")

    result = next(
        item for item in run.method_results
        if item.method == "Regula Falsi"
    )

    assert result.accuracy_validated is False
    assert result.converged is False
    assert result.passed is False
    assert result.status == "maximum_iterations_reached"
    assert result.absolute_error > 1e-4
