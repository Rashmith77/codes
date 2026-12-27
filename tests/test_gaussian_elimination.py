"""Tests for Gaussian elimination with partial pivoting."""

import numpy as np
import pytest

from src.linear_algebra.linear_systems.gaussian_elimination import (
    gaussian_elimination,
)


def test_basic_system():
    A = np.array([[2, 1], [1, -1]], dtype=float)
    b = np.array([5, 1], dtype=float)

    result = gaussian_elimination(A, b)

    assert np.allclose(result["solution"], [2, 1])
    assert result["residual_norm"] < 1e-12


def test_partial_pivoting():
    A = np.array([[0, 1], [2, 3]], dtype=float)
    b = np.array([1, 5], dtype=float)

    result = gaussian_elimination(A, b)

    assert np.allclose(result["solution"], [1, 1])
    assert result["residual_norm"] < 1e-12


def test_three_variable_system():
    A = np.array([
        [2, 1, -1],
        [-3, -1, 2],
        [-2, 1, 2]
    ], dtype=float)

    b = np.array([8, -11, -3], dtype=float)

    result = gaussian_elimination(A, b)

    assert np.allclose(result["solution"], [2, 3, -1])


def test_complex_system():
    A = np.array([
        [1 + 1j, 1],
        [1, 2 - 1j]
    ])

    expected = np.array([1 + 2j, 2 - 1j])
    b = A @ expected

    result = gaussian_elimination(A, b)

    assert np.allclose(result["solution"], expected)


def test_singular_matrix():
    A = np.array([[1, 2], [2, 4]], dtype=float)
    b = np.array([3, 6], dtype=float)

    with pytest.raises(np.linalg.LinAlgError):
        gaussian_elimination(A, b)


def test_incompatible_dimensions():
    A = np.eye(2)
    b = np.array([1, 2, 3])

    with pytest.raises(ValueError):
        gaussian_elimination(A, b)


def test_non_square_matrix():
    A = np.array([[1, 2, 3], [4, 5, 6]])
    b = np.array([1, 2])

    with pytest.raises(ValueError):
        gaussian_elimination(A, b)


def test_invalid_rhs_dimension():
    A = np.eye(2)
    b = np.array([[1], [2]])

    with pytest.raises(ValueError):
        gaussian_elimination(A, b)


def test_nan_rhs():
    A = np.eye(2)
    b = np.array([1, np.nan])

    with pytest.raises(ValueError):
        gaussian_elimination(A, b)


def test_original_system_residual():
    A = np.array([[2, 1], [1, -1]], dtype=float)
    b = np.array([5, 1], dtype=float)

    result = gaussian_elimination(A, b)

    expected_residual = A @ result["solution"] - b

    assert np.allclose(result["residual"], expected_residual)

@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_scaling_invariance(scale):
    """Uniformly scaling A and b must preserve the solution."""

    A = np.array([[4.0, 2.0], [1.0, 3.0]])
    expected = np.array([2.0, -1.0])
    b = A @ expected

    result = gaussian_elimination(scale * A, scale * b)

    np.testing.assert_allclose(
        result["solution"],
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
