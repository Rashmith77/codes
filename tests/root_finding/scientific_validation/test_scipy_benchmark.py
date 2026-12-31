import pytest

from src.root_finding.scientific_validation.scipy_benchmark import (
    run_all_scipy_benchmarks,
)


@pytest.fixture(scope="module")
def benchmark_runs():
    return run_all_scipy_benchmarks()


def test_all_five_benchmarks_are_executed(benchmark_runs):
    assert len(benchmark_runs) == 5


def test_all_seven_methods_are_executed(benchmark_runs):
    expected_methods = {
        "Bisection (SciPy)",
        "Regula Falsi (reference)",
        "Fixed-Point (SciPy)",
        "Newton-Raphson (SciPy)",
        "Secant (SciPy)",
        "Brent (SciPy)",
        "Ridder (SciPy)",
    }

    for run in benchmark_runs:
        actual_methods = {result.method for result in run.method_results}
        assert actual_methods == expected_methods


def test_all_benchmark_runs_pass(benchmark_runs):
    assert all(run.all_passed for run in benchmark_runs)


def test_all_methods_meet_accuracy_requirements(benchmark_runs):
    for run in benchmark_runs:
        for result in run.method_results:
            assert result.converged, (
                f"{run.benchmark_id}: {result.method} did not converge"
            )
            assert result.absolute_error is not None
            assert result.absolute_residual is not None
            assert result.absolute_error <= 1e-8
            assert result.absolute_residual <= 1e-8


def test_function_evaluations_are_recorded(benchmark_runs):
    for run in benchmark_runs:
        for result in run.method_results:
            assert result.function_evaluations > 0


def test_fixed_point_iteration_count_is_not_invented(benchmark_runs):
    for run in benchmark_runs:
        fixed_point = next(
            result
            for result in run.method_results
            if result.method == "Fixed-Point (SciPy)"
        )
        assert fixed_point.iterations is None


def test_reference_roots_are_preserved(benchmark_runs):
    expected_roots = {
        "linear": 3.0,
        "quadratic": 2.0,
        "cubic": 1.5213797068045676,
        "exponential": 1.0986122886681098,
        "multiple_root": 2.0,
    }

    for run in benchmark_runs:
        assert run.reference_root == pytest.approx(
            expected_roots[run.benchmark_id]
        )
