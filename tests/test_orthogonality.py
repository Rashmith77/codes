
"""Tests for orthogonal and unitary matrices."""

import numpy as np
import pytest

from src.linear_algebra.matrix_properties.orthogonality import (
    orthogonality_error,
    is_orthogonal,
    is_unitary,
    orthogonal_inverse,
    unitary_inverse,
)


def test_rotation_matrix_is_orthogonal():
    """A planar rotation preserves lengths and inner products."""

    theta = np.pi / 4

    Q = np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ])

    assert is_orthogonal(Q)


def test_identity_is_orthogonal():
    assert is_orthogonal(np.eye(3))


def test_non_orthogonal_matrix():
    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
    ])

    assert not is_orthogonal(A)



def test_complex_unitary_matrix():
    """The normalized complex Fourier matrix is unitary."""

    U = np.array([
        [1.0, 1.0],
        [1.0, -1.0],
    ], dtype=complex) / np.sqrt(2)

    # Multiply the second row by a complex phase.
    # Multiplication by a unit-modulus phase preserves unitarity.
    U[1, :] *= 1j

    assert np.allclose(
        U.conj().T @ U,
        np.eye(2),
        atol=1e-14,
    )

    assert is_unitary(U)



def test_real_orthogonal_matrix_is_unitary():
    Q = np.array([
        [0.0, -1.0],
        [1.0, 0.0],
    ])

    assert is_unitary(Q)


def test_orthogonal_inverse():
    Q = np.array([
        [0.0, -1.0],
        [1.0, 0.0],
    ])

    assert np.allclose(
        orthogonal_inverse(Q) @ Q,
        np.eye(2),
    )


def test_unitary_inverse():
    U = np.diag([1.0j, -1.0j])

    assert np.allclose(
        unitary_inverse(U) @ U,
        np.eye(2),
    )


def test_reject_non_orthogonal_inverse():
    with pytest.raises(ValueError):
        orthogonal_inverse(np.array([[1.0, 2.0], [3.0, 4.0]]))


def test_reject_complex_orthogonal_check():
    with pytest.raises(ValueError):
        is_orthogonal(np.eye(2, dtype=complex) * 1j)


def test_orthogonality_error():
    Q = np.eye(3)

    assert orthogonality_error(Q) < 1e-14


def test_invalid_tolerance():
    with pytest.raises(ValueError):
        is_unitary(np.eye(2), tolerance=-1)


def test_nonsquare_matrix():
    with pytest.raises(ValueError):
        is_unitary(np.ones((2, 3)))


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_extreme_scaled_identity_is_not_unitary(scale):
    A = scale * np.eye(2)
    assert not is_unitary(A)
    assert not is_orthogonal(A)


def test_orthogonality_error_unrepresentable_for_large_scaled_identity():
    A = 1e200 * np.eye(2)
    assert np.isinf(orthogonality_error(A))
