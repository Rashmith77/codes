"""Tests for comparative root-finding analysis."""

import math

import pytest

from src.root_finding.comparison import (
    MethodComparison,
    compare_root_finding_methods,
)


def benchmark_function(x):
    return x**3 - x - 2


def benchmark_iteration(x):
    return (x + 2) ** (1 / 3)


def run_benchmark(reference_root=1.5213797068):
    return compare_root_finding_methods(
        benchmark_function,
        interval=(1, 2),
        fixed_point_g=benchmark_iteration,
        fixed_point_x0=1.5,
        newton_x0=1.5,
        derivative=lambda x: 3 * x**2 - 1,
        secant_x0=1,
        secant_x1=2,
        reference_root=reference_root,
    )


def test_comparison_returns_all_seven_methods():
    results = run_benchmark()

    assert set(results) == {
        "Bisection",
        "Regula Falsi",
        "Fixed-Point",
        "Newton-Raphson",
        "Secant",
        "Brent",
        "Ridder",
    }


def test_comparison_records_are_immutable_dataclasses():
    results = run_benchmark()

    assert all(
        isinstance(item, MethodComparison)
        for item in results.values()
    )

    with pytest.raises(AttributeError):
        results["Bisection"].root = 0


def test_all_methods_approximate_reference_root():
    results = run_benchmark()

    for item in results.values():
        assert item.converged
        assert item.root == pytest.approx(
            1.5213797068, abs=1e-8
        )


def test_absolute_errors_are_calculated():
    results = run_benchmark()

    for item in results.values():
        assert item.absolute_error is not None
        assert item.absolute_error >= 0
        assert math.isfinite(item.absolute_error)


def test_absolute_residuals_are_calculated():
    results = run_benchmark()

    for item in results.values():
        assert item.absolute_residual >= 0
        assert item.absolute_residual < 1e-8


def test_function_evaluation_counts_are_positive():
    results = run_benchmark()

    for item in results.values():
        assert item.function_evaluations > 0


def test_newton_derivative_evaluations_are_recorded():
    results = run_benchmark()

    assert results["Newton-Raphson"].derivative_evaluations > 0


def test_other_methods_have_zero_derivative_evaluations():
    results = run_benchmark()

    for name, item in results.items():
        if name != "Newton-Raphson":
            assert item.derivative_evaluations == 0


def test_original_solver_results_are_preserved():
    results = run_benchmark()

    for item in results.values():
        assert item.result.root == item.root
        assert item.result.history is not None


def test_absolute_error_is_none_without_reference_root():
    results = run_benchmark(reference_root=None)

    for item in results.values():
        assert item.absolute_error is None


def test_comparison_rejects_non_callable_function():
    with pytest.raises(TypeError, match="callable"):
        compare_root_finding_methods(
            5,
            fixed_point_g=benchmark_iteration,
        )


def test_comparison_rejects_missing_fixed_point_function():
    with pytest.raises(TypeError, match="fixed_point_g"):
        compare_root_finding_methods(benchmark_function)


def test_comparison_rejects_invalid_interval():
    with pytest.raises(ValueError, match="interval"):
        compare_root_finding_methods(
            benchmark_function,
            interval=(1,),
            fixed_point_g=benchmark_iteration,
        )


def test_comparison_rejects_non_finite_reference_root():
    with pytest.raises(ValueError, match="finite"):
        compare_root_finding_methods(
            benchmark_function,
            fixed_point_g=benchmark_iteration,
            reference_root=math.inf,
        )


def test_comparison_rejects_invalid_reference_root_type():
    with pytest.raises(TypeError, match="real number"):
        compare_root_finding_methods(
            benchmark_function,
            fixed_point_g=benchmark_iteration,
            reference_root="1.5",
        )
