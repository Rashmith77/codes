
"""
Tests for QR decomposition.
"""

import numpy as np
import pytest

from src.linear_algebra.decompositions.qr_decomposition import (
    qr_decomposition,
)


def test_square_matrix():
    """Square matrices must reconstruct correctly."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    result = qr_decomposition(A)

    assert np.allclose(
        result["Q"] @ result["R"],
        A,
    )


def test_tall_matrix():
    """Reduced QR must support tall matrices."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    result = qr_decomposition(A)

    assert result["Q"].shape == (3, 2)
    assert result["R"].shape == (2, 2)
    assert np.allclose(result["Q"] @ result["R"], A)


def test_wide_matrix():
    """Reduced QR must support wide matrices."""

    A = np.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
    ])

    result = qr_decomposition(A)

    assert result["Q"].shape == (2, 2)
    assert result["R"].shape == (2, 3)
    assert np.allclose(result["Q"] @ result["R"], A)


def test_orthogonality():
    """Q must have orthonormal columns."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    result = qr_decomposition(A)

    Q = result["Q"]

    assert np.allclose(
        Q.T @ Q,
        np.eye(Q.shape[1]),
    )


def test_complex_matrix():
    """Complex matrices require conjugate-transpose orthogonality."""

    A = np.array([
        [1.0 + 1.0j, 2.0],
        [3.0j, 4.0 - 1.0j],
    ])

    result = qr_decomposition(A)

    Q = result["Q"]

    assert np.allclose(
        Q.conj().T @ Q,
        np.eye(Q.shape[1]),
    )

    assert np.allclose(Q @ result["R"], A)


def test_upper_triangular_R():
    """R must be upper triangular for square matrices."""

    A = np.array([
        [2.0, 1.0],
        [3.0, 4.0],
    ])

    result = qr_decomposition(A)

    assert np.allclose(
        result["R"],
        np.triu(result["R"]),
    )


def test_complete_qr():
    """Complete QR must return a square Q."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    result = qr_decomposition(A, mode="complete")

    assert result["Q"].shape == (3, 3)
    assert result["R"].shape == (3, 2)

    assert np.allclose(
        result["Q"] @ result["R"],
        A,
    )


def test_zero_matrix():
    """Zero matrices must be handled correctly."""

    A = np.zeros((3, 2))

    result = qr_decomposition(A)

    assert np.allclose(result["Q"] @ result["R"], A)


def test_invalid_mode():
    """Unsupported QR modes must be rejected."""

    with pytest.raises(ValueError):
        qr_decomposition(np.eye(2), mode="invalid")


def test_empty_matrix():
    """Empty matrices must be rejected."""

    with pytest.raises(ValueError):
        qr_decomposition(np.empty((0, 2)))


def test_rank_deficient_matrix():
    """QR must reconstruct a matrix with dependent columns."""

    A = np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [3.0, 6.0, 9.0],
    ])

    result = qr_decomposition(A)

    assert np.allclose(
        result["Q"] @ result["R"],
        A,
        atol=1e-12,
    )

    assert result["orthogonality_error"] < 1e-12


def test_nearly_dependent_columns():
    """QR should retain good orthogonality for nearly dependent columns."""

    A = np.array([
        [1.0, 1.0],
        [1.0, 1.0 + 1e-12],
        [1.0, 1.0 - 1e-12],
    ])

    result = qr_decomposition(A)

    assert np.allclose(
        result["Q"] @ result["R"],
        A,
        atol=1e-12,
    )

    assert result["orthogonality_error"] < 1e-12


def test_rectangular_complete_orthogonality():
    """Complete QR must produce a square orthogonal Q."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    result = qr_decomposition(A, mode="complete")

    Q = result["Q"]

    assert Q.shape == (3, 3)

    assert np.allclose(
        Q.T @ Q,
        np.eye(3),
        atol=1e-12,
    )


def test_complex_unitary_property():
    """Complex QR must satisfy Q†Q = I."""

    A = np.array([
        [1.0 + 2.0j, 3.0 - 1.0j],
        [2.0 - 1.0j, 4.0 + 3.0j],
        [1.0 + 0.0j, 2.0 + 2.0j],
    ])

    result = qr_decomposition(A)

    Q = result["Q"]

    assert np.allclose(
        Q.conj().T @ Q,
        np.eye(Q.shape[1]),
        atol=1e-12,
    )
