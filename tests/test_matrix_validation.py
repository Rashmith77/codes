
"""
Tests for matrix validation and standardization.

These tests cover valid real and complex matrices, invalid
dimensions, empty matrices, non-finite values, and data types.
"""

import numpy as np
import pytest

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)


def test_valid_real_matrix():
    """A normal real-valued matrix should be accepted."""
    matrix = [[1, 2], [3, 4]]

    result = validate_matrix(matrix)

    assert result.shape == (2, 2)
    assert np.issubdtype(result.dtype, np.floating)


def test_valid_complex_matrix():
    """Complex-valued matrices must be supported."""
    matrix = [[1 + 2j, 3], [4j, 5 - 1j]]

    result = validate_matrix(matrix)

    assert np.iscomplexobj(result)


def test_rectangular_matrix():
    """Rectangular matrices are valid unless square=True."""
    matrix = [[1, 2, 3], [4, 5, 6]]

    result = validate_matrix(matrix)

    assert result.shape == (2, 3)


def test_square_matrix_requirement():
    """A rectangular matrix must fail a square-matrix check."""
    matrix = [[1, 2, 3], [4, 5, 6]]

    with pytest.raises(ValueError):
        validate_matrix(matrix, square=True)


def test_one_dimensional_input_rejected():
    """A vector must not be silently treated as a matrix."""
    with pytest.raises(ValueError):
        validate_matrix([1, 2, 3])


def test_empty_matrix_rejected():
    """Empty matrices are rejected by default."""
    with pytest.raises(ValueError):
        validate_matrix(np.empty((0, 0)))


def test_nan_rejected():
    """NaN values must be rejected."""
    matrix = [[1.0, np.nan], [3.0, 4.0]]

    with pytest.raises(ValueError):
        validate_matrix(matrix)


def test_infinity_rejected():
    """Infinite values must be rejected."""
    matrix = [[1.0, np.inf], [3.0, 4.0]]

    with pytest.raises(ValueError):
        validate_matrix(matrix)


def test_string_matrix_rejected():
    """Non-numerical matrices must be rejected."""
    matrix = [["a", "b"], ["c", "d"]]

    with pytest.raises(TypeError):
        validate_matrix(matrix)


def test_allow_empty_option():
    """The explicit allow_empty option permits empty matrices."""
    matrix = np.empty((0, 2))

    result = validate_matrix(matrix, allow_empty=True)

    assert result.shape == (0, 2)
