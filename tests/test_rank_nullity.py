"""Tests for matrix rank, nullity, and the rank-nullity theorem."""

import numpy as np
import pytest

from src.linear_algebra.vector_spaces.rank_nullity import (
    matrix_rank_rref,
    matrix_rank_svd,
    matrix_nullity,
    rank_nullity_theorem,
)


def test_full_rank_square_matrix():
    A = np.array([
        [1, 2],
        [3, 4]
    ])

    assert matrix_rank_rref(A) == 2
    assert matrix_rank_svd(A) == 2


def test_rank_deficient_matrix():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [3, 6, 9]
    ])

    assert matrix_rank_rref(A) == 1
    assert matrix_rank_svd(A) == 1


def test_rectangular_matrix():
    A = np.array([
        [1, 2, 3, 4],
        [2, 4, 6, 8]
    ])

    assert matrix_rank_svd(A) == 1
    assert matrix_nullity(A) == 3


def test_zero_matrix():
    A = np.zeros((3, 4))

    assert matrix_rank_svd(A) == 0
    assert matrix_nullity(A) == 4


def test_complex_matrix():
    A = np.array([
        [1 + 1j, 2],
        [2 + 2j, 4]
    ])

    assert matrix_rank_svd(A) == 1


def test_rank_nullity_theorem():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ])

    result = rank_nullity_theorem(A)

    assert result["rank"] == 1
    assert result["nullity"] == 2
    assert result["rank_plus_nullity"] == 3
    assert result["theorem_holds"] is True


def test_rank_nullity_with_rref():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ])

    result = rank_nullity_theorem(A, method="rref")

    assert result["rank"] == 1
    assert result["nullity"] == 2
    assert result["theorem_holds"] is True


def test_custom_svd_tolerance():
    A = np.diag([1.0, 1e-12])

    assert matrix_rank_svd(A, tolerance=1e-10) == 1


def test_invalid_tolerance():
    A = np.eye(2)

    with pytest.raises(ValueError):
        matrix_rank_svd(A, tolerance=-1)


def test_invalid_method():
    A = np.eye(2)

    with pytest.raises(ValueError):
        matrix_nullity(A, method="invalid")
