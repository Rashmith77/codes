
"""
Tests for Singular Value Decomposition.
"""

import numpy as np
import pytest

from src.linear_algebra.decompositions.svd_decomposition import (
    svd_decomposition,
)


def test_square_matrix():
    """SVD must reconstruct a square matrix."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    result = svd_decomposition(A)

    assert np.allclose(result["reconstructed_matrix"], A)


def test_tall_matrix():
    """Reduced SVD must support tall matrices."""

    A = np.arange(12.0).reshape(4, 3)

    result = svd_decomposition(A)

    assert result["U"].shape == (4, 3)
    assert result["Sigma"].shape == (3, 3)
    assert result["Vh"].shape == (3, 3)



def test_wide_matrix():
    """Reduced SVD must support wide matrices."""

    A = np.arange(12.0).reshape(3, 4)

    result = svd_decomposition(A)

    assert result["U"].shape == (3, 3)
    assert result["Sigma"].shape == (3, 3)
    assert result["Vh"].shape == (3, 4)

    # Verify that the factors reconstruct the original matrix.
    assert np.allclose(
        result["U"] @ result["Sigma"] @ result["Vh"],
        A,
    )



def test_complex_matrix():
    """Complex SVD must reconstruct using conjugate transpose."""

    A = np.array([
        [1.0 + 1.0j, 2.0],
        [3.0j, 4.0 - 1.0j],
    ])

    result = svd_decomposition(A)

    assert np.allclose(
        result["U"] @ result["Sigma"] @ result["Vh"],
        A,
    )


def test_singular_values_nonnegative():
    """Singular values must be nonnegative."""

    A = np.random.default_rng(42).normal(size=(5, 3))

    result = svd_decomposition(A)

    assert np.all(result["singular_values"] >= 0)


def test_singular_values_descending():
    """Singular values must be returned in descending order."""

    A = np.random.default_rng(42).normal(size=(5, 3))

    result = svd_decomposition(A)

    values = result["singular_values"]

    assert np.all(values[:-1] >= values[1:])


def test_left_orthogonality():
    """Left singular vectors must be orthonormal."""

    A = np.random.default_rng(42).normal(size=(5, 3))

    result = svd_decomposition(A)

    U = result["U"]

    assert np.allclose(
        U.conj().T @ U,
        np.eye(U.shape[1]),
    )


def test_right_orthogonality():
    """Right singular vectors must be orthonormal."""

    A = np.random.default_rng(42).normal(size=(5, 3))

    result = svd_decomposition(A)

    Vh = result["Vh"]

    assert np.allclose(
        Vh @ Vh.conj().T,
        np.eye(Vh.shape[0]),
    )


def test_rank_deficient_matrix():
    """SVD must identify a rank-deficient matrix."""

    A = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [3.0, 6.0, 9.0],
    ])

    result = svd_decomposition(A)

    assert result["numerical_rank"] == 1


def test_zero_matrix():
    """Zero matrix must have numerical rank zero."""

    A = np.zeros((3, 2))

    result = svd_decomposition(A)

    assert result["numerical_rank"] == 0
    assert np.allclose(result["singular_values"], 0)


def test_full_matrices():
    """Full SVD must return complete unitary bases."""

    A = np.random.default_rng(42).normal(size=(4, 2))

    result = svd_decomposition(A, full_matrices=True)

    assert result["U"].shape == (4, 4)
    assert result["Vh"].shape == (2, 2)


def test_invalid_full_matrices():
    """Invalid full_matrices arguments must be rejected."""

    with pytest.raises(ValueError):
        svd_decomposition(np.eye(2), full_matrices="yes")


def test_reconstruction_error():
    """SVD reconstruction error must be small."""

    A = np.random.default_rng(42).normal(size=(6, 4))

    result = svd_decomposition(A)

    assert result["normalized_reconstruction_error"] < 1e-12
