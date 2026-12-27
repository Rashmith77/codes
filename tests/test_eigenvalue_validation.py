
"""
Tests for eigenvalue matrix validation.
"""

import numpy as np
import pytest

from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)


def test_valid_real_matrix():
    matrix = [[1, 2], [3, 4]]

    result = validate_eigenvalue_matrix(matrix)

    assert result.shape == (2, 2)
    assert np.issubdtype(result.dtype, np.floating)


def test_valid_complex_matrix():
    matrix = [[1 + 2j, 0], [0, 3 - 1j]]

    result = validate_eigenvalue_matrix(matrix)

    assert np.iscomplexobj(result)


def test_reject_non_square_matrix():
    with pytest.raises(ValueError):
        validate_eigenvalue_matrix([[1, 2, 3], [4, 5, 6]])


def test_reject_one_dimensional_input():
    with pytest.raises(ValueError):
        validate_eigenvalue_matrix([1, 2, 3])


def test_reject_empty_matrix():
    with pytest.raises(ValueError):
        validate_eigenvalue_matrix(np.empty((0, 0)))


def test_reject_nan():
    with pytest.raises(ValueError):
        validate_eigenvalue_matrix([[1, np.nan], [2, 3]])


def test_reject_infinity():
    with pytest.raises(ValueError):
        validate_eigenvalue_matrix([[1, np.inf], [2, 3]])


def test_reject_string_matrix():
    with pytest.raises(TypeError):
        validate_eigenvalue_matrix([["a", "b"], ["c", "d"]])
