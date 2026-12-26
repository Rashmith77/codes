

import numpy as np
import pytest



from src.main import (
    matrix_add,
    matrix_subtract,
    matrix_multiply,
    matrix_determinant,
    matrix_inverse
)

A = np.array([[1, 2], [3, 4]], dtype=float)
B = np.array([[5, 6], [7, 8]], dtype=float)


def test_matrix_addition():
    expected = np.array([[6, 8], [10, 12]])
    assert np.array_equal(matrix_add(A, B), expected)


def test_matrix_subtraction():
    expected = np.array([[-4, -4], [-4, -4]])
    assert np.array_equal(matrix_subtract(A, B), expected)


def test_matrix_multiplication():
    expected = np.array([[19, 22], [43, 50]])
    assert np.array_equal(matrix_multiply(A, B), expected)


def test_determinant():
    assert np.isclose(matrix_determinant(A), -2)


def test_matrix_inverse():
    expected = np.array([
        [-2, 1],
        [1.5, -0.5]
    ])
    assert np.allclose(matrix_inverse(A), expected)


def test_singular_matrix_inverse():
    singular = np.array([[2, 4], [1, 2]])

    with pytest.raises(ValueError):
        matrix_inverse(singular)


def test_invalid_addition_dimensions():
    C = np.array([[1, 2, 3], [4, 5, 6]])

    with pytest.raises(ValueError):
        matrix_add(A, C)
