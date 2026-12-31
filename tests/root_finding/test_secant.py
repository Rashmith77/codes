"""Tests for the Secant root-finding method."""

import math

import pytest

from src.root_finding import secant


def test_secant_cubic_benchmark():
    result = secant(
        lambda x: x**3 - x - 2,
        1,
        2,
    )

    assert result.converged
    assert result.root == pytest.approx(1.5213797068, abs=1e-9)
    assert abs(result.function_value) <= 1e-10


def test_secant_square_root_two():
    result = secant(
        lambda x: x**2 - 2,
        1,
        2,
    )

    assert result.converged
    assert result.root == pytest.approx(math.sqrt(2), abs=1e-9)


def test_secant_linear_equation():
    result = secant(
        lambda x: 2 * x - 6,
        1,
        5,
    )

    assert result.converged
    assert result.root == pytest.approx(3.0)


def test_secant_initial_left_estimate_is_root():
    result = secant(lambda x: x**2 - 4, 2, 3)

    assert result.converged
    assert result.root == 2
    assert result.iterations == 0
    assert result.function_evaluations == 1


def test_secant_initial_right_estimate_is_root():
    result = secant(lambda x: x**2 - 4, 1, 2)

    assert result.converged
    assert result.root == 2
    assert result.iterations == 0


def test_secant_records_iteration_history():
    result = secant(
        lambda x: x**2 - 2,
        1,
        2,
    )

    assert len(result.history) == result.iterations

    for record in result.history:
        assert record.error_estimate >= 0
        assert math.isfinite(record.next_estimate)


def test_secant_history_is_immutable():
    result = secant(
        lambda x: x**2 - 2,
        1,
        2,
    )

    assert isinstance(result.history, tuple)


def test_secant_counts_function_evaluations():
    calls = []

    def function(x):
        calls.append(x)
        return x**2 - 2

    result = secant(function, 1, 2)

    assert result.function_evaluations == len(calls)
    assert result.function_evaluations == result.iterations + 2


def test_secant_zero_denominator():
    result = secant(
        lambda x: x**2 + 1,
        -1,
        1,
    )

    assert not result.converged
    assert result.status == "zero_denominator"
    assert result.iterations == 0


def test_secant_maximum_iterations():
    result = secant(
        lambda x: x**2 - 2,
        1,
        2,
        abs_tol=1e-30,
        rel_tol=0,
        max_iterations=1,
    )

    assert not result.converged
    assert result.status == "maximum_iterations_reached"
    assert result.iterations == 1


def test_secant_rejects_non_callable():
    with pytest.raises(TypeError, match="callable"):
        secant(5, 1, 2)


def test_secant_rejects_equal_initial_estimates():
    with pytest.raises(ValueError, match="different"):
        secant(lambda x: x**2 - 2, 1, 1)


def test_secant_rejects_non_finite_initial_estimate():
    with pytest.raises(ValueError, match="finite"):
        secant(lambda x: x**2 - 2, 1, math.inf)


def test_secant_rejects_non_finite_function_values():
    with pytest.raises(ValueError, match="non-finite"):
        secant(lambda x: math.nan, 1, 2)


def test_secant_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        secant(lambda x: x**2 - 2, 1, 2, abs_tol=-1)


def test_secant_rejects_zero_tolerances():
    with pytest.raises(ValueError, match="positive"):
        secant(
            lambda x: x**2 - 2,
            1,
            2,
            abs_tol=0,
            rel_tol=0,
        )


def test_secant_rejects_invalid_max_iterations():
    with pytest.raises(ValueError, match="positive"):
        secant(
            lambda x: x**2 - 2,
            1,
            2,
            max_iterations=0,
        )


def test_secant_relative_tolerance():
    result = secant(
        lambda x: x**2 - 2,
        1,
        2,
        abs_tol=0,
        rel_tol=1e-8,
    )

    assert result.converged
    assert result.error_estimate <= 1e-8 * abs(result.root)
