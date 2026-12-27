
"""Tests for linear-system residual and backward-error analysis."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.residual_analysis import (
    analyze_linear_system_residual,
)


def test_exact_solution_has_zero_residual():
    A = np.array([[2.0, 1.0], [1.0, -1.0]])
    x = np.array([2.0, 1.0])
    b = A @ x

    result = analyze_linear_system_residual(A, x, b)

    assert result["residual_norm"] == 0.0
    assert result["backward_error"] == 0.0


def test_backward_error_is_nonnegative():
    A = np.array([[2.0, 1.0], [1.0, 3.0]])
    x = np.array([1.0, 2.0])
    b = np.array([4.0, 8.1])

    result = analyze_linear_system_residual(A, x, b)

    assert result["backward_error"] >= 0.0


def test_backward_error_is_scale_invariant():
    A = np.array([[4.0, 2.0], [1.0, 3.0]])
    x = np.array([2.0, -1.0])
    b = A @ x + np.array([1e-8, -2e-8])

    original = analyze_linear_system_residual(A, x, b)

    for scale in [1e-100, 1e100]:
        scaled = analyze_linear_system_residual(
            scale * A,
            x,
            scale * b,
        )

        np.testing.assert_allclose(
            scaled["backward_error"],
            original["backward_error"],
            rtol=1e-7,
        )


def test_complex_residual_analysis():
    A = np.array([[2 + 1j, 1], [1j, 3 - 1j]])
    x = np.array([1 + 2j, 2 - 1j])
    b = A @ x

    result = analyze_linear_system_residual(A, x, b)

    assert result["residual_norm"] < 1e-12
    assert result["backward_error"] < 1e-12


def test_rejects_incompatible_dimensions():
    with pytest.raises(ValueError):
        analyze_linear_system_residual(
            np.eye(2),
            np.array([1.0]),
            np.array([1.0, 2.0]),
        )


def test_rejects_nonfinite_solution():
    with pytest.raises(ValueError):
        analyze_linear_system_residual(
            np.eye(2),
            np.array([1.0, np.nan]),
            np.array([1.0, 2.0]),
        )


def test_rejects_nonfinite_rhs():
    with pytest.raises(ValueError):
        analyze_linear_system_residual(
            np.eye(2),
            np.array([1.0, 2.0]),
            np.array([1.0, np.inf]),
        )


def test_zero_system():
    A = np.zeros((2, 2))
    x = np.zeros(2)
    b = np.zeros(2)

    result = analyze_linear_system_residual(A, x, b)

    assert result["residual_norm"] == 0.0
    assert result["backward_error"] == 0.0
