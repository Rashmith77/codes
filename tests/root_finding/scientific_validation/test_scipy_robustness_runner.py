"""Tests for SciPy robustness experiments."""

import pytest

from src.root_finding.scientific_validation.scipy_robustness_runner import (
    run_scipy_robustness_benchmark,
    run_all_scipy_robustness_benchmarks,
)


def test_all_stress_cases_run_seven_scipy_reference_methods():
    runs = run_all_scipy_robustness_benchmarks()

    assert len(runs) == 8
    assert sum(len(run.method_results) for run in runs) == 56
    assert all(len(run.method_results) == 7 for run in runs)


def test_results_include_accuracy_and_normalized_residual_metrics():
    run = run_scipy_robustness_benchmark("R03_rapid_exponential")

    for result in run.method_results:
        if result.root is not None:
            assert result.absolute_error is not None
            assert result.absolute_residual is not None
            assert result.normalized_residual is not None
            assert isinstance(result.accuracy_validated, bool)


def test_regula_falsi_reference_is_clearly_labelled():
    run = run_scipy_robustness_benchmark("R01_multiple_root")

    result = next(
        item for item in run.method_results
        if item.method == "Regula Falsi (reference)"
    )

    assert result.method.endswith("(reference)")


def test_invalid_tolerance_is_rejected():
    with pytest.raises(ValueError):
        run_scipy_robustness_benchmark(
            "R01_multiple_root",
            root_tolerance=0,
        )


def test_unknown_benchmark_is_rejected():
    with pytest.raises(ValueError):
        run_scipy_robustness_benchmark("R99_unknown")
