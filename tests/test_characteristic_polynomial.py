
"""
Tests for characteristic polynomial calculations.
"""

import numpy as np
import pytest

from src.linear_algebra.eigenvalues.characteristic_polynomial import (
    characteristic_polynomial,
)


def test_diagonal_matrix():
    """A diagonal matrix has its diagonal entries as eigenvalues."""

    A = np.diag([2.0, 3.0])

    coefficients = characteristic_polynomial(A)

    expected = np.array([1.0, -5.0, 6.0])

    assert np.allclose(coefficients, expected)


def test_upper_triangular_matrix():
    """The eigenvalues of a triangular matrix are its diagonal entries."""

    A = np.array([
        [2.0, 1.0],
        [0.0, 3.0],
    ])

    coefficients = characteristic_polynomial(A)

    expected = np.array([1.0, -5.0, 6.0])

    assert np.allclose(coefficients, expected)


def test_identity_matrix():
    """The characteristic polynomial of I is (lambda - 1)^n."""

    A = np.eye(3)

    coefficients = characteristic_polynomial(A)

    expected = np.array([1.0, -3.0, 3.0, -1.0])

    assert np.allclose(coefficients, expected)


def test_known_three_by_three_matrix():
    """Check a matrix with a known characteristic polynomial."""

    A = np.diag([1.0, 2.0, 4.0])

    coefficients = characteristic_polynomial(A)

    expected = np.array([1.0, -7.0, 14.0, -8.0])

    assert np.allclose(coefficients, expected)


def test_complex_matrix():
    """Characteristic polynomial calculations must support complex matrices."""

    A = np.diag([1.0 + 1.0j, 2.0 - 1.0j])

    coefficients = characteristic_polynomial(A)

    expected = np.poly([1.0 + 1.0j, 2.0 - 1.0j])

    assert np.allclose(coefficients, expected)


def test_leading_coefficient_is_one():
    """The characteristic polynomial must be monic."""

    A = np.array([
        [4.0, 2.0],
        [1.0, 3.0],
    ])

    coefficients = characteristic_polynomial(A)

    assert np.isclose(coefficients[0], 1.0)


def test_reject_non_square_matrix():
    """A characteristic polynomial requires a square matrix."""

    A = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ])

    with pytest.raises(ValueError):
        characteristic_polynomial(A)
