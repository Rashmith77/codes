"""Tests for REF and RREF algorithms."""

import numpy as np
import pytest

from src.linear_algebra.vector_spaces.row_reduction import (
    row_echelon_form,
    reduced_row_echelon_form,
)


def test_row_echelon_form():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1]
    ], dtype=float)

    ref, pivots = row_echelon_form(A)

    assert pivots == [0, 1]
    assert np.allclose(ref, [
        [2, 4, 6],
        [0, -1, -2],
        [0, 0, 0]
    ])


def test_reduced_row_echelon_form():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1]
    ], dtype=float)

    rref, pivots = reduced_row_echelon_form(A)

    assert pivots == [0, 1]

    assert np.allclose(rref, [
        [1, 0, -1],
        [0, 1, 2],
        [0, 0, 0]
    ])


def test_row_swap_with_partial_pivoting():
    A = np.array([
        [0, 1],
        [2, 3]
    ], dtype=float)

    ref, pivots = row_echelon_form(A)

    assert pivots == [0, 1]
    assert np.allclose(ref, [
        [2, 3],
        [0, 1]
    ])


def test_rectangular_matrix():
    A = np.array([
        [1, 2, 3, 4],
        [2, 4, 6, 8]
    ], dtype=float)

    rref, pivots = reduced_row_echelon_form(A)

    assert pivots == [0]
    assert np.allclose(rref, [
        [1, 2, 3, 4],
        [0, 0, 0, 0]
    ])


def test_complex_matrix():
    A = np.array([
        [1 + 1j, 2],
        [2 + 2j, 4]
    ], dtype=complex)

    rref, pivots = reduced_row_echelon_form(A)

    assert pivots == [0]
    assert np.allclose(rref, [
        [1, 1 - 1j],
        [0, 0]
    ])


def test_zero_matrix():
    A = np.zeros((3, 4))

    rref, pivots = reduced_row_echelon_form(A)

    assert pivots == []
    assert np.allclose(rref, A)


def test_custom_tolerance():
    A = np.array([
        [1.0, 0.0],
        [0.0, 1e-12]
    ])

    rref, pivots = reduced_row_echelon_form(
        A,
        tolerance=1e-10
    )

    assert pivots == [0]


def test_negative_tolerance_rejected():
    A = np.eye(2)

    with pytest.raises(ValueError):
        row_echelon_form(A, tolerance=-1)


def test_nan_tolerance_rejected():
    A = np.eye(2)

    with pytest.raises(ValueError):
        row_echelon_form(A, tolerance=np.nan)
