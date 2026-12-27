
"""
Tests for basic matrix arithmetic.

These tests verify mathematical correctness, complex-number
support, matrix dimensions, and invalid input handling.
"""

import numpy as np
import pytest

from src.linear_algebra.basic_operations.matrix_arithmetic import (
    matrix_add,
    matrix_subtract,
    matrix_multiply,
    scalar_multiply,
    matrix_transpose,
    matrix_conjugate_transpose,
    matrix_trace,
    matrix_determinant,
    matrix_slogdet,
    matrix_inverse,
    matrix_norm,
    identity_matrix,
    zero_matrix,
)


def test_matrix_addition():
    """Verify element-wise matrix addition."""
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])

    expected = np.array([[6, 8], [10, 12]])

    assert np.array_equal(matrix_add(A, B), expected)


def test_matrix_subtraction():
    """Verify element-wise matrix subtraction."""
    A = np.array([[5, 6], [7, 8]])
    B = np.array([[1, 2], [3, 4]])

    expected = np.array([[4, 4], [4, 4]])

    assert np.array_equal(matrix_subtract(A, B), expected)


def test_matrix_multiplication():
    """Verify standard matrix multiplication."""
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])

    expected = np.array([[19, 22], [43, 50]])

    assert np.array_equal(matrix_multiply(A, B), expected)


def test_rectangular_matrix_multiplication():
    """Verify multiplication of compatible rectangular matrices."""
    A = np.array([[1, 2, 3], [4, 5, 6]])
    B = np.array([[1, 2], [3, 4], [5, 6]])

    result = matrix_multiply(A, B)

    assert result.shape == (2, 2)
    assert np.array_equal(result, [[22, 28], [49, 64]])


def test_incompatible_matrix_multiplication():
    """Incompatible inner dimensions must raise an exception."""
    A = np.ones((2, 3))
    B = np.ones((2, 2))

    with pytest.raises(ValueError):
        matrix_multiply(A, B)


def test_scalar_multiplication():
    """Verify scalar multiplication."""
    A = np.array([[1, 2], [3, 4]])

    expected = np.array([[2, 4], [6, 8]])

    assert np.array_equal(scalar_multiply(2, A), expected)


def test_complex_scalar_multiplication():
    """Verify multiplication by a complex scalar."""
    A = np.array([[1, 2]])

    result = scalar_multiply(1j, A)

    assert np.array_equal(result, [[1j, 2j]])


def test_transpose():
    """Verify that rows and columns are exchanged."""
    A = np.array([[1, 2, 3], [4, 5, 6]])

    expected = np.array([[1, 4], [2, 5], [3, 6]])

    assert np.array_equal(matrix_transpose(A), expected)


def test_conjugate_transpose():
    """Verify conjugation and transposition."""
    A = np.array([[1 + 2j, 3 - 4j]])

    expected = np.array([[1 - 2j], [3 + 4j]])

    assert np.array_equal(matrix_conjugate_transpose(A), expected)


def test_trace():
    """Verify the sum of diagonal elements."""
    A = np.array([[1, 2], [3, 4]])

    assert matrix_trace(A) == 5


def test_determinant():
    """Verify determinant calculation."""
    A = np.array([[1, 2], [3, 4]])

    assert np.isclose(matrix_determinant(A), -2)


def test_slogdet():
    """Verify the sign and logarithm of determinant."""
    A = np.array([[1, 2], [3, 4]])

    sign, log_abs_det = matrix_slogdet(A)

    assert sign == -1
    assert np.isclose(log_abs_det, np.log(2))


def test_matrix_inverse():
    """Verify the inverse through the identity property."""
    A = np.array([[1, 2], [3, 4]], dtype=float)

    inverse = matrix_inverse(A)

    assert np.allclose(A @ inverse, np.eye(2))


def test_singular_matrix_inverse():
    """A singular matrix must not have an inverse."""
    A = np.array([[1, 2], [2, 4]], dtype=float)

    with pytest.raises(ValueError):
        matrix_inverse(A)


def test_small_but_invertible_matrix():
    """A small determinant alone must not imply singularity."""
    A = np.diag([1e-8, 1e-8])

    inverse = matrix_inverse(A)

    assert np.allclose(A @ inverse, np.eye(2))


def test_frobenius_norm():
    """Verify the Frobenius norm."""
    A = np.array([[3, 0], [0, 4]])

    assert np.isclose(matrix_norm(A), 5)


def test_identity_matrix():
    """Verify identity matrix construction."""
    I = identity_matrix(3)

    assert np.array_equal(I, np.eye(3))


def test_zero_matrix():
    """Verify rectangular zero matrix construction."""
    Z = zero_matrix(2, 3)

    assert np.array_equal(Z, np.zeros((2, 3)))


def test_invalid_identity_size():
    """Identity matrix size must be positive."""
    with pytest.raises(ValueError):
        identity_matrix(0)


def test_invalid_zero_matrix_dimensions():
    """Zero matrix dimensions must be positive."""
    with pytest.raises(ValueError):
        zero_matrix(2, 0)


def test_invalid_scalar():
    """Non-finite scalar multiplication must be rejected."""
    A = np.eye(2)

    with pytest.raises(ValueError):
        scalar_multiply(np.inf, A)
