"""Tests for the Regula Falsi root-finding method."""

import math

import pytest

from src.root_finding import regula_falsi


def test_regula_falsi_cubic_benchmark():
    result = regula_falsi(lambda x: x**3 - x - 2, 1, 2)

    assert result.converged
    assert result.root == pytest.approx(1.5213797068, abs=1e-8)
    assert abs(result.function_value) < 1e-8
    assert result.status in ("converged", "exact_root")


def test_regula_falsi_endpoint_root():
    result = regula_falsi(lambda x: x**2 - 4, 2, 5)

    assert result.root == 2
    assert result.iterations == 0
    assert result.converged
    assert result.status == "endpoint_root"
    assert result.function_evaluations == 1


def test_regula_falsi_right_endpoint_root():
    result = regula_falsi(lambda x: x - 3, 1, 3)

    assert result.root == 3
    assert result.converged


def test_regula_falsi_exact_root():
    result = regula_falsi(lambda x: x - 1.5, 1, 2)

    assert result.root == pytest.approx(1.5)
    assert result.converged
    assert result.status == "exact_root"


def test_regula_falsi_records_iteration_history():
    result = regula_falsi(lambda x: x**3 - x - 2, 1, 2)

    assert len(result.history) == result.iterations
    assert result.history[0].estimate == pytest.approx(4 / 3)

    for record in result.history:
        assert record.left < record.estimate < record.right
        assert math.isfinite(record.function_value)


def test_regula_falsi_counts_function_evaluations():
    calls = []

    def function(x):
        calls.append(x)
        return x**3 - x - 2

    result = regula_falsi(function, 1, 2)

    assert result.function_evaluations == len(calls)
    assert result.function_evaluations == result.iterations + 2


def test_regula_falsi_history_is_immutable():
    result = regula_falsi(lambda x: x**2 - 2, 1, 2)

    assert isinstance(result.history, tuple)


def test_regula_falsi_negative_interval():
    result = regula_falsi(lambda x: x**2 - 2, -2, -1)

    assert result.converged
    assert result.root == pytest.approx(-math.sqrt(2), abs=1e-8)


def test_regula_falsi_rejects_same_sign_interval():
    with pytest.raises(ValueError, match="opposite signs"):
        regula_falsi(lambda x: x**2 + 1, -1, 1)


def test_regula_falsi_rejects_reversed_interval():
    with pytest.raises(ValueError, match="a < b"):
        regula_falsi(lambda x: x, 2, 1)


def test_regula_falsi_rejects_non_finite_function_values():
    with pytest.raises(ValueError, match="non-finite"):
        regula_falsi(lambda x: math.nan, 1, 2)


def test_regula_falsi_rejects_invalid_tolerance():
    with pytest.raises(ValueError, match="non-negative"):
        regula_falsi(lambda x: x - 1.5, 1, 2, abs_tol=-1)


def test_regula_falsi_rejects_zero_tolerances():
    with pytest.raises(ValueError, match="positive"):
        regula_falsi(
            lambda x: x - 1.5,
            1,
            2,
            abs_tol=0,
            rel_tol=0,
        )


def test_regula_falsi_rejects_non_callable():
    with pytest.raises(TypeError, match="callable"):
        regula_falsi(5, 1, 2)


def test_regula_falsi_maximum_iterations():
    result = regula_falsi(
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


def test_regula_falsi_relative_tolerance():
    result = regula_falsi(
        lambda x: x**2 - 2,
        1,
        2,
        abs_tol=0,
        rel_tol=1e-6,
    )

    assert result.converged
    assert result.error_bound <= 1e-6 * abs(result.root)
