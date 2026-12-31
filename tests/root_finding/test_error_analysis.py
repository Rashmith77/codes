
"""Tests for numerical root-finding error analysis."""

import math

import pytest

from src.root_finding.scientific_validation.error_analysis import (
    ErrorMetrics,
    calculate_absolute_error,
    calculate_relative_error,
    calculate_absolute_residual,
    calculate_error_metrics,
)


def test_absolute_error():
    assert calculate_absolute_error(2.1, 2.0) == pytest.approx(0.1)


def test_absolute_error_is_non_negative():
    assert calculate_absolute_error(1.0, 2.0) >= 0


def test_relative_error():
    assert calculate_relative_error(2.1, 2.0) == pytest.approx(0.05)


def test_relative_error_with_negative_reference():
    assert calculate_relative_error(-2.1, -2.0) == pytest.approx(0.05)


def test_relative_error_with_zero_reference():
    assert calculate_relative_error(0.1, 0.0) is None


def test_relative_error_for_exact_root():
    assert calculate_relative_error(2.0, 2.0) == 0.0


def test_absolute_residual():
    f = lambda x: x**2 - 4

    assert calculate_absolute_residual(f, 2.1) == pytest.approx(0.41)


def test_absolute_residual_at_exact_root():
    f = lambda x: x**2 - 4

    assert calculate_absolute_residual(f, 2.0) == 0.0


def test_error_metrics():
    f = lambda x: x**2 - 4

    metrics = calculate_error_metrics(f, 2.1, 2.0)

    assert isinstance(metrics, ErrorMetrics)
    assert metrics.absolute_error == pytest.approx(0.1)
    assert metrics.relative_error == pytest.approx(0.05)
    assert metrics.absolute_residual == pytest.approx(0.41)


def test_error_metrics_are_immutable():
    metrics = ErrorMetrics(0.1, 0.05, 0.41)

    with pytest.raises(AttributeError):
        metrics.absolute_error = 0.2


@pytest.mark.parametrize(
    "value",
    [math.inf, -math.inf, math.nan],
)
def test_absolute_error_rejects_non_finite_values(value):
    with pytest.raises(ValueError):
        calculate_absolute_error(value, 2.0)


@pytest.mark.parametrize(
    "value",
    [True, "2.0", None],
)
def test_absolute_error_rejects_invalid_types(value):
    with pytest.raises(TypeError):
        calculate_absolute_error(value, 2.0)


def test_residual_rejects_non_callable_function():
    with pytest.raises(TypeError, match="callable"):
        calculate_absolute_residual(5, 2.0)


def test_residual_rejects_non_finite_function_output():
    with pytest.raises(ValueError, match="non-finite"):
        calculate_absolute_residual(lambda x: math.nan, 2.0)


def test_residual_rejects_non_numeric_function_output():
    with pytest.raises(TypeError, match="real number"):
        calculate_absolute_residual(lambda x: "invalid", 2.0)

