
"""
Tests for numerical matrix diagonalization.
"""

import numpy as np
import pytest

from src.linear_algebra.diagonalization.diagonalization import (
    diagonalize_matrix,
)


def test_diagonal_matrix():
    """An already diagonal matrix must be diagonalizable."""

    A = np.diag([2.0, 3.0, 4.0])

    result = diagonalize_matrix(A)

    assert result["is_diagonalizable"]
    assert result["numerical_rank"] == 3

    assert np.allclose(
        result["P"] @ result["D"] @ result["P_inverse"],
        A,
    )


def test_symmetric_matrix():
    """A real symmetric matrix must be diagonalizable."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    result = diagonalize_matrix(A, hermitian=True)

    assert result["is_diagonalizable"]

    assert np.allclose(
        result["reconstructed_matrix"],
        A,
    )


def test_hermitian_matrix():
    """A complex Hermitian matrix must be diagonalizable."""

    A = np.array([
        [2.0, 1.0j],
        [-1.0j, 3.0],
    ])

    result = diagonalize_matrix(A, hermitian=True)

    assert result["is_diagonalizable"]

    assert np.allclose(
        result["P"].conj().T @ result["P"],
        np.eye(2),
    )

    assert np.allclose(
        result["reconstructed_matrix"],
        A,
    )


def test_jordan_block_is_not_diagonalizable():
    """A defective Jordan block must fail the full-rank test."""

    A = np.array([
        [2.0, 1.0],
        [0.0, 2.0],
    ])

    result = diagonalize_matrix(A)

    assert not result["is_diagonalizable"]
    assert result["numerical_rank"] < 2
    assert result["P_inverse"] is None


def test_distinct_eigenvalues():
    """A matrix with distinct eigenvalues is diagonalizable."""

    A = np.array([
        [1.0, 2.0],
        [0.0, 3.0],
    ])

    result = diagonalize_matrix(A)

    assert result["is_diagonalizable"]
    assert result["numerical_rank"] == 2


def test_complex_diagonalizable_matrix():
    """A complex matrix with independent eigenvectors is diagonalizable."""

    A = np.array([
        [1.0, 1.0j],
        [0.0, 2.0],
    ])

    result = diagonalize_matrix(A)

    assert result["is_diagonalizable"]

    assert np.allclose(
        result["reconstructed_matrix"],
        A,
    )


def test_reconstruction_error_is_small():
    """A well-conditioned diagonalizable matrix should reconstruct accurately."""

    A = np.array([
        [4.0, 1.0],
        [1.0, 3.0],
    ])

    result = diagonalize_matrix(A)

    assert result["normalized_reconstruction_error"] < 1e-12


def test_condition_number_is_finite_for_well_conditioned_case():
    """The eigenvector matrix should have a finite condition number."""

    A = np.diag([1.0, 2.0, 3.0])

    result = diagonalize_matrix(A)

    assert np.isfinite(result["condition_number"])


def test_invalid_non_square_matrix():
    """Reject non-square input matrices."""

    A = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ])

    with pytest.raises(ValueError):
        diagonalize_matrix(A)


def test_invalid_tolerance():
    """Reject negative numerical-rank tolerances."""

    A = np.eye(2)

    with pytest.raises(ValueError):
        diagonalize_matrix(A, tolerance=-1.0)


def test_eigenvector_equation():
    """Every eigenvector column must satisfy its eigenvalue equation."""

    A = np.array([
        [3.0, 1.0],
        [1.0, 2.0],
    ])

    result = diagonalize_matrix(A)

    for index, eigenvalue in enumerate(result["eigenvalues"]):
        vector = result["P"][:, index]

        assert np.allclose(
            A @ vector,
            eigenvalue * vector,
        )

def test_diagonalization_returns_independent_validity_flags():
    """Rank and reconstruction validity must be reported separately."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    result = diagonalize_matrix(A)

    assert result["has_full_numerical_rank"]
    assert result["reconstruction_valid"]
    assert result["eigenpair_residual_valid"]
    assert result["is_diagonalizable"]


def test_eigenpair_matrix_residual_is_small():
    """The complete matrix equation A P = P D must hold numerically."""

    A = np.array([
        [4.0, 1.0, 0.5],
        [1.0, 3.0, 0.2],
        [0.5, 0.2, 2.0],
    ])

    result = diagonalize_matrix(A, hermitian=True)

    assert result["eigenpair_residual_norm"] < 1e-12
    assert result["normalized_eigenpair_residual"] < 1e-12


def test_defective_matrix_reports_missing_full_rank():
    """A defective matrix must not produce a valid diagonalization."""

    A = np.array([
        [5.0, 1.0, 0.0],
        [0.0, 5.0, 0.0],
        [0.0, 0.0, 2.0],
    ])

    result = diagonalize_matrix(A)

    assert not result["is_diagonalizable"]
    assert not result["has_full_numerical_rank"]
    assert result["P_inverse"] is None


def test_ill_conditioning_is_reported():
    """A poorly conditioned eigenvector basis must be identified."""

    A = np.array([
        [1.0, 1.0],
        [0.0, 1.0 + 1e-8],
    ])

    result = diagonalize_matrix(A)

    assert result["has_full_numerical_rank"]
    assert result["condition_number"] > 1e6
    assert result["is_ill_conditioned"]


def test_reconstruction_tolerance_is_independent_of_rank_tolerance():
    """The reconstruction tolerance must be separately configurable."""

    A = np.array([
        [2.0, 1.0],
        [1.0, 3.0],
    ])

    result = diagonalize_matrix(
        A,
        tolerance=1e-15,
        reconstruction_tolerance=1e-10,
    )

    assert result["tolerance"] == 1e-15
    assert result["reconstruction_tolerance"] == 1e-10


def test_invalid_reconstruction_tolerance():
    """Negative reconstruction tolerances must be rejected."""

    with pytest.raises(ValueError):
        diagonalize_matrix(
            np.eye(2),
            reconstruction_tolerance=-1.0,
        )


def test_hermitian_diagonalization_has_unitary_eigenvectors():
    """Hermitian eigendecomposition should produce an orthonormal basis."""

    A = np.array([
        [3.0, 1.0j],
        [-1.0j, 4.0],
    ])

    result = diagonalize_matrix(A, hermitian=True)

    assert result["is_diagonalizable"]

    assert np.allclose(
        result["P"].conj().T @ result["P"],
        np.eye(2),
        atol=1e-12,
    )


def test_diagonalization_diagnostics_are_finite_for_zero_matrix():
    """The zero matrix must not cause undefined diagnostic values."""

    result = diagonalize_matrix(np.zeros((3, 3)))

    assert result["is_diagonalizable"]
    assert result["condition_number"] == pytest.approx(1.0)
    assert result["normalized_reconstruction_error"] == 0.0
    assert result["normalized_eigenpair_residual"] == 0.0
