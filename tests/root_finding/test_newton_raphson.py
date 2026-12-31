"""Tests for the Newton-Raphson root-finding method."""

import math

import pytest

from src.root_finding import newton_raphson


def test_newton_raphson_cubic_benchmark():
    result = newton_raphson(
        lambda x: x**3 - x - 2,
        1.5,
        df=lambda x: 3 * x**2 - 1,
    )

    assert result.converged
    assert result.root == pytest.approx(1.5213797068, abs=1e-10)
    assert abs(result.function_value) <= 1e-10


def test_newton_raphson_numerical_derivative():
    result = newton_raphson(
        lambda x: x**3 - x - 2,
        1.5,
    )

    assert result.converged
    assert result.root == pytest.approx(1.5213797068, abs=1e-8)


def test_newton_raphson_square_root_two():
    result = newton_raphson(
        lambda x: x**2 - 2,
        1.0,
        df=lambda x: 2 * x,
    )

    assert result.converged
    assert result.root == pytest.approx(math.sqrt(2), abs=1e-10)


def test_newton_raphson_initial_guess_is_root():
    result = newton_raphson(
        lambda x: x**2 - 4,
        2,
        df=lambda x: 2 * x,
    )

    assert result.converged
    assert result.iterations == 0
    assert result.status == "initial_guess_is_root"


def test_newton_raphson_zero_derivative():
    result = newton_raphson(
        lambda x: x**2 + 1,
        0,
        df=lambda x: 2 * x,
    )

    assert not result.converged
    assert result.status == "zero_derivative"


def test_newton_raphson_records_history():
    result = newton_raphson(
        lambda x: x**2 - 2,
        1,
        df=lambda x: 2 * x,
    )

    assert len(result.history) == result.iterations
    assert result.history[0].current_estimate == 1
    assert result.history[0].derivative_value == 2


def test_newton_raphson_history_is_immutable():
    result = newton_raphson(
        lambda x: x**2 - 2,
        1,
        df=lambda x: 2 * x,
    )

    assert isinstance(result.history, tuple)


def test_newton_raphson_function_evaluation_count():
    calls = []

    def f(x):
        calls.append(x)
        return x**2 - 2

    result = newton_raphson(f, 1, df=lambda x: 2 * x)

    assert result.function_evaluations == len(calls)


def test_newton_raphson_numerical_derivative_evaluation_count():
    calls = []

    def f(x):
        calls.append(x)
        return x**2 - 2

    result = newton_raphson(f, 1)

    assert result.function_evaluations == len(calls)
    assert result.derivative_evaluations == result.iterations


def test_newton_raphson_maximum_iterations():
    result = newton_raphson(
        lambda x: x**2 - 2,
        1,
        df=lambda x: 2 * x,
        max_iterations=1,
        abs_tol=1e-15,
        rel_tol=0,
    )

    assert not result.converged
    assert result.status == "maximum_iterations_reached"


def test_newton_raphson_rejects_non_callable():
    with pytest.raises(TypeError, match="callable"):
        newton_raphson(5, 1)


def test_newton_raphson_rejects_invalid_derivative():
    with pytest.raises(TypeError, match="df must be callable"):
        newton_raphson(lambda x: x**2, 1, df=5)


def test_newton_raphson_rejects_non_finite_function_value():
    with pytest.raises(ValueError, match="non-finite"):
        newton_raphson(lambda x: math.nan, 1)


def test_newton_raphson_rejects_negative_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        newton_raphson(
            lambda x: x**2 - 2,
            1,
            abs_tol=-1,
        )


def test_newton_raphson_rejects_zero_tolerances():
    with pytest.raises(ValueError, match="positive"):
        newton_raphson(
            lambda x: x,
            1,
            abs_tol=0,
            rel_tol=0,
        )


def test_newton_raphson_rejects_invalid_max_iterations():
    with pytest.raises(ValueError, match="positive"):
        newton_raphson(
            lambda x: x**2 - 2,
            1,
            max_iterations=0,
        )
