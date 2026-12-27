"""Tests for column space, row space, and null space bases."""

import numpy as np

from src.linear_algebra.vector_spaces.subspaces import (
    column_space_basis,
    row_space_basis,
    null_space_basis,
    fundamental_subspaces,
    left_null_space_basis,
)


def test_column_space_basis():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1]
    ], dtype=float)

    basis = column_space_basis(A)

    assert basis.shape == (3, 2)

    # Every basis vector must be an original column of A.
    assert np.allclose(basis, A[:, [0, 1]])


def test_row_space_basis():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6],
        [1, 1, 1]
    ], dtype=float)

    basis = row_space_basis(A)

    assert basis.shape == (2, 3)

    # The basis rows must be independent.
    assert np.linalg.matrix_rank(basis) == 2


def test_null_space_basis():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ], dtype=float)

    basis = null_space_basis(A)

    assert basis.shape == (3, 2)

    # Every basis vector must satisfy A x = 0.
    assert np.allclose(A @ basis, 0.0)


def test_null_space_basis_is_independent():
    A = np.array([
        [1, 1, 1]
    ], dtype=float)

    basis = null_space_basis(A)

    assert np.linalg.matrix_rank(basis) == 2


def test_full_column_rank_null_space():
    A = np.array([
        [1, 0],
        [0, 1],
        [1, 1]
    ], dtype=float)

    basis = null_space_basis(A)

    assert basis.shape == (2, 0)


def test_zero_matrix_subspaces():
    A = np.zeros((2, 3))

    column_basis = column_space_basis(A)
    row_basis = row_space_basis(A)
    null_basis = null_space_basis(A)

    assert column_basis.shape == (2, 0)
    assert row_basis.shape == (0, 3)
    assert null_basis.shape == (3, 3)

    assert np.allclose(A @ null_basis, 0.0)


def test_complex_null_space():
    A = np.array([
        [1 + 1j, 2],
        [2 + 2j, 4]
    ], dtype=complex)

    basis = null_space_basis(A)

    assert basis.shape == (2, 1)
    assert np.allclose(A @ basis, 0.0)


def test_fundamental_subspaces():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ], dtype=float)

    result = fundamental_subspaces(A)

    assert result["column_space_dimension"] == 1
    assert result["row_space_dimension"] == 1
    assert result["null_space_dimension"] == 2

    assert np.allclose(
        A @ result["null_space_basis"],
        0.0
    )


def test_left_null_space_basis():
    A = np.array([
        [1, 2, 3],
        [2, 4, 6]
    ], dtype=float)

    basis = left_null_space_basis(A)

    assert basis.shape == (2, 1)
    assert np.allclose(A.T @ basis, 0.0)


def test_complex_left_null_space():
    A = np.array([
        [1 + 1j, 2],
        [2 + 2j, 4]
    ], dtype=complex)

    basis = left_null_space_basis(A)

    assert basis.shape == (2, 1)
    assert np.allclose(A.conj().T @ basis, 0.0)


def test_fundamental_subspaces_include_all_four_spaces():
    """Verify all four bases and dimensions for a rectangular matrix."""
    A = np.array([
        [1., 2., 3.],
        [2., 4., 6.]
    ])

    result = fundamental_subspaces(A)

    assert result["column_space_dimension"] == 1
    assert result["row_space_dimension"] == 1
    assert result["null_space_dimension"] == 2
    assert result["left_null_space_dimension"] == 1

    assert result["column_space_basis"].shape == (2, 1)
    assert result["row_space_basis"].shape == (1, 3)
    assert result["null_space_basis"].shape == (3, 2)
    assert result["left_null_space_basis"].shape == (2, 1)

    assert np.allclose(A @ result["null_space_basis"], 0.0)
    assert np.allclose(
        A.T @ result["left_null_space_basis"], 0.0
    )


def test_fundamental_subspaces_complex_matrix():
    """Verify all four subspaces for a complex-valued matrix."""
    A = np.array([
        [1 + 1j, 2],
        [2 + 2j, 4]
    ], dtype=complex)

    result = fundamental_subspaces(A)

    assert result["column_space_dimension"] == 1
    assert result["row_space_dimension"] == 1
    assert result["null_space_dimension"] == 1
    assert result["left_null_space_dimension"] == 1

    assert np.allclose(A @ result["null_space_basis"], 0.0)
    assert np.allclose(
        A.conj().T @ result["left_null_space_basis"], 0.0
    )


def test_fundamental_subspaces_rank_dimension_identities():
    """Check the dimension identities for a rectangular matrix."""
    A = np.array([
        [1., 2., 3., 4.],
        [2., 4., 6., 8.],
        [0., 1., 1., 0.]
    ])

    result = fundamental_subspaces(A)
    rank = np.linalg.matrix_rank(A)

    assert result["column_space_dimension"] == rank
    assert result["row_space_dimension"] == rank
    assert (
        result["column_space_dimension"]
        + result["null_space_dimension"]
        == A.shape[1]
    )
    assert (
        result["row_space_dimension"]
        + result["left_null_space_dimension"]
        == A.shape[0]
    )
