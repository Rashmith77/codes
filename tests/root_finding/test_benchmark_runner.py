"""Tests for automated root-finding benchmark execution."""

import pytest

from src.root_finding.scientific_validation.benchmark_runner import (
    BenchmarkMethodResult,
    BenchmarkRun,
    run_all_benchmarks,
    run_benchmark,
)


EXPECTED_METHODS = {
    "Bisection",
    "Regula Falsi",
    "Fixed-Point",
    "Newton-Raphson",
    "Secant",
    "Brent",
    "Ridder",
}


def test_run_all_benchmarks_returns_all_registered_benchmarks():
    reports = run_all_benchmarks()

    assert len(reports) == 5
    assert {report.benchmark_id for report in reports} == {
        "linear",
        "quadratic",
        "cubic",
        "exponential",
        "multiple_root",
    }


@pytest.mark.parametrize(
    "benchmark_id",
    ["linear", "quadratic", "cubic", "exponential", "multiple_root"],
)
def test_all_methods_pass_each_benchmark(benchmark_id):
    report = run_benchmark(benchmark_id)

    assert isinstance(report, BenchmarkRun)
    assert report.all_passed
    assert len(report.method_results) == 7

    for result in report.method_results:
        assert result.passed
        assert result.converged
        assert result.root is not None
        assert result.absolute_error <= 1e-8
        assert result.absolute_residual <= 1e-8


def test_each_benchmark_contains_all_seven_methods():
    for report in run_all_benchmarks():
        assert {item.method for item in report.method_results} == EXPECTED_METHODS


def test_method_results_preserve_solver_history():
    report = run_benchmark("cubic")

    for result in report.method_results:
        assert isinstance(result.history, tuple)
        assert result.solver_result is not None
        assert result.iterations == result.solver_result.iterations
        assert result.history == result.solver_result.history


def test_method_results_include_evaluation_counts():
    report = run_benchmark("cubic")

    for result in report.method_results:
        assert result.function_evaluations > 0
        assert result.derivative_evaluations >= 0

    newton = next(
        item for item in report.method_results
        if item.method == "Newton-Raphson"
    )
    assert newton.derivative_evaluations > 0


def test_multiple_root_benchmark_converges():
    report = run_benchmark("multiple_root")

    assert report.all_passed

    fixed_point_result = next(
        item for item in report.method_results
        if item.method == "Fixed-Point"
    )
    assert fixed_point_result.passed


def test_unknown_benchmark_raises_value_error():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        run_benchmark("unknown")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"root_tolerance": 0},
        {"residual_tolerance": 0},
        {"root_tolerance": -1},
        {"residual_tolerance": -1},
        {"abs_tol": -1},
        {"rel_tol": -1},
        {"abs_tol": 0, "rel_tol": 0},
        {"max_iterations": 0},
    ],
)
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        run_benchmark("cubic", **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"root_tolerance": float("nan")},
        {"residual_tolerance": float("inf")},
        {"abs_tol": float("nan")},
        {"rel_tol": float("inf")},
    ],
)
def test_non_finite_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        run_benchmark("cubic", **kwargs)


def test_boolean_tolerance_is_rejected():
    with pytest.raises(TypeError):
        run_benchmark("cubic", root_tolerance=True)


def test_boolean_iteration_limit_is_rejected():
    with pytest.raises(TypeError):
        run_benchmark("cubic", max_iterations=True)


def test_execution_error_does_not_stop_other_methods(monkeypatch):
    import src.root_finding.scientific_validation.benchmark_runner as runner

    def failing_solver(*args, **kwargs):
        raise RuntimeError("simulated solver failure")

    monkeypatch.setattr(runner, "bisection", failing_solver)

    report = runner.run_benchmark("cubic")

    assert not report.all_passed

    bisection_result = report.method_results[0]
    assert bisection_result.method == "Bisection"
    assert not bisection_result.passed
    assert bisection_result.status == "execution_error"
    assert "simulated solver failure" in bisection_result.error

    # The other five solvers must still execute successfully.
    assert all(item.passed for item in report.method_results[1:])


def test_failed_result_has_no_solver_result_or_history():
    import src.root_finding.scientific_validation.benchmark_runner as runner

    def failing_solver(*args, **kwargs):
        raise RuntimeError("failure")

    original = runner.bisection
    try:
        runner.bisection = failing_solver
        report = runner.run_benchmark("linear")
    finally:
        runner.bisection = original

    result = report.method_results[0]
    assert result.solver_result is None
    assert result.history == ()
    assert result.root is None
