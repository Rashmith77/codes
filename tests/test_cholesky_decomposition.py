
"""
Tests for Cholesky decomposition.
"""

import numpy as np
import pytest

from src.linear_algebra.decompositions.cholesky_decomposition import (
    cholesky_decomposition,
)


def test_real_positive_definite_matrix():
    """A real positive-definite matrix must decompose correctly."""

    A = np.array([
        [4.0, 2.0],
        [2.0, 3.0],
    ])

    result = cholesky_decomposition(A)

    L = result["L"]

    assert np.allclose(L @ L.T, A)
    assert np.allclose(L, np.tril(L))
    assert np.all(np.diag(L) > 0)


def test_complex_hermitian_matrix():
    """Complex Hermitian matrices must use conjugate transpose."""

    A = np.array([
        [4.0, 1.0 + 1.0j],
        [1.0 - 1.0j, 5.0],
    ])

    result = cholesky_decomposition(A)

    L = result["L"]

    assert np.allclose(
        L @ L.conj().T,
        A,
    )


def test_identity_matrix():
    """Identity matrix must return identity Cholesky factor."""

    A = np.eye(3)

    result = cholesky_decomposition(A)

    assert np.allclose(result["L"], A)


def test_non_positive_definite_matrix():
    """Indefinite matrices must be rejected."""

    A = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
    ])

    with pytest.raises(ValueError):
        cholesky_decomposition(A)


def test_singular_matrix():
    """Positive-semidefinite singular matrices are not positive definite."""

    A = np.array([
        [1.0, 1.0],
        [1.0, 1.0],
    ])

    with pytest.raises(ValueError):
        cholesky_decomposition(A)


def test_non_hermitian_matrix():
    """Non-Hermitian matrices must be rejected."""

    A = np.array([
        [2.0, 1.0],
        [0.0, 2.0],
    ])

    with pytest.raises(ValueError):
        cholesky_decomposition(A)


def test_invalid_tolerance():
    """Negative tolerances must be rejected."""

    with pytest.raises(ValueError):
        cholesky_decomposition(np.eye(2), tolerance=-1)


def test_zero_matrix():
    """Zero matrix is not positive definite."""

    with pytest.raises(ValueError):
        cholesky_decomposition(np.zeros((2, 2)))


def test_reconstruction_diagnostics():
    """Reconstruction error should be small."""

    A = np.array([
        [5.0, 1.0],
        [1.0, 3.0],
    ])

    result = cholesky_decomposition(A)

    assert result["reconstruction_error"] < 1e-12
    assert result["is_positive_definite"] is True
