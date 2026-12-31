"""Tests for the Fixed-Point Iteration method."""

import math

import pytest

from src.root_finding import fixed_point


def test_fixed_point_square_root_two():
    result = fixed_point(
        lambda x: 0.5 * (x + 2 / x),
        1.0,
    )

    assert result.converged
    assert result.root == pytest.approx(math.sqrt(2), abs=1e-10)
    assert result.status in ("converged", "exact_fixed_point")


def test_fixed_point_linear_equation():
    result = fixed_point(
        lambda x: 0.5 * x + 1,
        0,
    )

    assert result.converged
    assert result.root == pytest.approx(2.0, abs=1e-9)


def test_fixed_point_exact_fixed_point():
    result = fixed_point(lambda x: x, 3.0)

    assert result.converged
    assert result.root == 3.0
    assert result.status == "exact_fixed_point"
    assert result.iterations == 1


def test_fixed_point_records_iteration_history():
    result = fixed_point(
        lambda x: 0.5 * x + 1,
        0,
    )

    assert len(result.history) == result.iterations
    assert result.history[0].current_estimate == 0
    assert result.history[0].next_estimate == 1


def test_fixed_point_history_is_immutable():
    result = fixed_point(
        lambda x: 0.5 * x + 1,
        0,
    )

    assert isinstance(result.history, tuple)


def test_fixed_point_counts_function_evaluations():
    calls = []

    def g(x):
        calls.append(x)
        return 0.5 * x + 1

    result = fixed_point(g, 0)

    assert result.function_evaluations == len(calls)
    assert result.function_evaluations == result.iterations


def test_fixed_point_maximum_iterations():
    result = fixed_point(
        lambda x: 2 * x + 1,
        1,
        max_iterations=5,
    )

    assert not result.converged
    assert result.status == "maximum_iterations_reached"
    assert result.iterations == 5


def test_fixed_point_rejects_non_callable():
    with pytest.raises(TypeError, match="callable"):
        fixed_point(5, 1)


def test_fixed_point_rejects_non_finite_initial_value():
    with pytest.raises(ValueError, match="finite"):
        fixed_point(lambda x: x, math.inf)


def test_fixed_point_rejects_non_finite_function_value():
    with pytest.raises(ValueError, match="non-finite"):
        fixed_point(lambda x: math.nan, 1)


def test_fixed_point_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        fixed_point(lambda x: x, 1, abs_tol=-1)


def test_fixed_point_rejects_zero_tolerances():
    with pytest.raises(ValueError, match="positive"):
        fixed_point(
            lambda x: x,
            1,
            abs_tol=0,
            rel_tol=0,
        )


def test_fixed_point_rejects_invalid_max_iterations():
    with pytest.raises(ValueError, match="positive"):
        fixed_point(lambda x: x, 1, max_iterations=0)


def test_fixed_point_relative_tolerance():
    result = fixed_point(
        lambda x: 0.5 * x + 1,
        0,
        abs_tol=0,
        rel_tol=1e-8,
    )

    assert result.converged
    assert result.error_estimate <= 1e-8 * abs(result.root)


def test_fixed_point_history_iteration_numbers():
    result = fixed_point(
        lambda x: 0.5 * x + 1,
        0,
    )

    assert [
        item.iteration for item in result.history
    ] == list(range(1, result.iterations + 1))
