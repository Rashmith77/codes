
"""
Tests for numerical eigenspace calculations.
"""

import numpy as np
import pytest

from src.linear_algebra.eigenvalues.eigenspaces import (
    eigenspace_basis,
)


def test_simple_eigenvalue_eigenspace():
    """A simple eigenvalue should have a one-dimensional eigenspace."""

    A = np.diag([2.0, 3.0, 4.0])

    result = eigenspace_basis(A, 2.0)

    assert result["geometric_multiplicity"] == 1

    basis = result["basis"]

    assert np.allclose(A @ basis, 2.0 * basis)


def test_repeated_eigenvalue_with_multiple_eigenvectors():
    """A repeated diagonal eigenvalue can have a multidimensional eigenspace."""

    A = np.diag([2.0, 2.0, 3.0])

    result = eigenspace_basis(A, 2.0)

    assert result["geometric_multiplicity"] == 2

    assert np.allclose(
        A @ result["basis"],
        2.0 * result["basis"],
    )


def test_defective_matrix_eigenspace():
    """A Jordan block has a repeated eigenvalue but one eigenvector direction."""

    A = np.array([
        [2.0, 1.0],
        [0.0, 2.0],
    ])

    result = eigenspace_basis(A, 2.0)

    assert result["geometric_multiplicity"] == 1

    assert np.allclose(
        A @ result["basis"],
        2.0 * result["basis"],
    )


def test_complex_eigenspace():
    """Complex eigenvalues must produce valid complex eigenspaces."""

    A = np.array([
        [1.0, -1.0],
        [1.0, 1.0],
    ])

    eigenvalue = 1.0 + 1.0j

    result = eigenspace_basis(A, eigenvalue)

    assert result["geometric_multiplicity"] == 1

    assert np.allclose(
        A @ result["basis"],
        eigenvalue * result["basis"],
    )


def test_basis_vectors_are_orthonormal():
    """SVD produces an orthonormal basis for the numerical null space."""

    A = np.diag([3.0, 3.0, 5.0])

    result = eigenspace_basis(A, 3.0)

    basis = result["basis"]

    assert np.allclose(
        basis.conj().T @ basis,
        np.eye(2),
    )


def test_zero_matrix_eigenspace():
    """Every vector belongs to the zero matrix's zero eigenspace."""

    A = np.zeros((3, 3))

    result = eigenspace_basis(A, 0.0)

    assert result["geometric_multiplicity"] == 3


def test_invalid_eigenvalue():
    """Reject non-finite eigenvalues."""

    A = np.eye(2)

    with pytest.raises(ValueError):
        eigenspace_basis(A, np.inf)


def test_invalid_tolerance():
    """Reject negative tolerances."""

    A = np.eye(2)

    with pytest.raises(ValueError):
        eigenspace_basis(A, 1.0, tolerance=-1.0)


def test_eigenspace_residual_is_small():
    """Every basis vector must approximately satisfy Av = lambda*v."""

    A = np.diag([4.0, 4.0, 7.0])

    result = eigenspace_basis(A, 4.0)

    residual = (
        A @ result["basis"]
        - 4.0 * result["basis"]
    )

    assert np.linalg.norm(residual) < 1e-12
