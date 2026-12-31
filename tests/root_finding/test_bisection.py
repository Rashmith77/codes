"""Tests for the bisection root-finding method."""

import math

import pytest

from src.root_finding import bisection


def test_bisection_cubic_benchmark():
    result = bisection(lambda x: x**3 - x - 2, 1, 2)

    assert result.converged
    assert result.root == pytest.approx(1.5213797068, abs=1e-9)
    assert abs(result.function_value) < 1e-8
    assert result.status == "converged"


def test_bisection_endpoint_root():
    result = bisection(lambda x: x**2 - 4, 2, 5)

    assert result.root == 2
    assert result.iterations == 0
    assert result.converged
    assert result.status == "endpoint_root"


def test_bisection_right_endpoint_root():
    result = bisection(lambda x: x - 3, 1, 3)

    assert result.root == 3
    assert result.converged


def test_bisection_exact_midpoint_root():
    result = bisection(lambda x: x - 1.5, 1, 2)

    assert result.root == 1.5
    assert result.converged
    assert result.status == "exact_midpoint_root"


def test_bisection_error_bound():
    result = bisection(lambda x: x**2 - 2, 1, 2, abs_tol=1e-8)

    assert result.converged
    assert result.error_bound <= 1e-8


def test_bisection_maximum_iterations():
    result = bisection(
        lambda x: x**2 - 2,
        1,
        2,
        abs_tol=1e-15,
        rel_tol=0,
        max_iterations=1,
    )

    assert not result.converged
    assert result.status == "maximum_iterations_reached"


def test_bisection_rejects_same_sign_interval():
    with pytest.raises(ValueError, match="opposite signs"):
        bisection(lambda x: x**2 + 1, -1, 1)


def test_bisection_rejects_reversed_interval():
    with pytest.raises(ValueError, match="a < b"):
        bisection(lambda x: x, 2, 1)


def test_bisection_rejects_non_finite_function_values():
    with pytest.raises(ValueError, match="non-finite"):
        bisection(lambda x: math.nan, 1, 2)


def test_bisection_rejects_invalid_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        bisection(lambda x: x - 1.5, 1, 2, abs_tol=-1)


def test_bisection_rejects_zero_tolerances():
    with pytest.raises(ValueError, match="positive"):
        bisection(lambda x: x - 1.5, 1, 2, abs_tol=0, rel_tol=0)


def test_bisection_rejects_non_callable():
    with pytest.raises(TypeError, match="callable"):
        bisection(5, 1, 2)


def test_bisection_records_iteration_history():
    result = bisection(lambda x: x**2 - 2, 1, 2)

    assert len(result.history) == result.iterations
    assert result.history[0].midpoint == 1.5
    assert result.history[0].function_value == pytest.approx(0.25)

    for record in result.history:
        assert record.left < record.midpoint < record.right
        assert record.error_bound >= 0


def test_bisection_counts_function_evaluations():
    calls = []

    def function(x):
        calls.append(x)
        return x**2 - 2

    result = bisection(function, 1, 2)

    assert result.function_evaluations == len(calls)
    assert result.function_evaluations == result.iterations + 3


def test_bisection_endpoint_evaluation_count():
    calls = []

    def function(x):
        calls.append(x)
        return x - 1

    result = bisection(function, 1, 2)

    assert result.converged
    assert result.status == "endpoint_root"
    assert result.function_evaluations == 1
    assert calls == [1.0]


def test_bisection_history_is_immutable():
    result = bisection(lambda x: x**2 - 2, 1, 2)

    assert isinstance(result.history, tuple)
    assert result.history


def test_bisection_history_iterations_are_sequential():
    result = bisection(lambda x: x**2 - 2, 1, 2)

    assert [
        record.iteration for record in result.history
    ] == list(range(1, result.iterations + 1))


def test_bisection_negative_interval():
    result = bisection(lambda x: x**2 - 2, -2, -1)

    assert result.converged
    assert result.root == pytest.approx(-2**0.5, abs=1e-9)


def test_bisection_relative_tolerance():
    result = bisection(
        lambda x: x**2 - 2,
        1,
        2,
        abs_tol=0,
        rel_tol=1e-8,
    )

    assert result.converged
    assert result.error_bound <= 1e-8 * abs(result.root)
