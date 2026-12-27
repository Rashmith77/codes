
"""
Tests for simultaneous diagonalization of commuting Hermitian matrices.
"""

import numpy as np
import pytest

from src.linear_algebra.diagonalization.simultaneous_diagonalization import (
    simultaneous_diagonalize,
)


def test_two_diagonal_matrices():
    """Two diagonal matrices share the standard basis."""

    A = np.diag([1.0, 2.0, 3.0])
    B = np.diag([4.0, 5.0, 6.0])

    result = simultaneous_diagonalize(A, B)

    assert result["is_simultaneously_diagonalizable"]

    assert np.allclose(result["reconstructed_A"], A)
    assert np.allclose(result["reconstructed_B"], B)


def test_two_commuting_symmetric_matrices():
    """Commuting real symmetric matrices have a common orthonormal basis."""

    A = np.array([
        [2.0, 0.0],
        [0.0, 3.0],
    ])

    B = np.array([
        [4.0, 0.0],
        [0.0, 5.0],
    ])

    result = simultaneous_diagonalize(A, B)

    assert result["commutator_norm"] < 1e-12
    assert np.allclose(result["reconstructed_A"], A)
    assert np.allclose(result["reconstructed_B"], B)


def test_complex_commuting_hermitian_matrices():
    """Complex commuting Hermitian matrices must share a basis."""

    U = np.array([
        [1.0, 1.0j],
        [1.0j, 1.0],
    ]) / np.sqrt(2.0)

    A = U @ np.diag([1.0, 2.0]) @ U.conj().T
    B = U @ np.diag([3.0, 4.0]) @ U.conj().T

    result = simultaneous_diagonalize(A, B)

    assert np.allclose(result["reconstructed_A"], A)
    assert np.allclose(result["reconstructed_B"], B)


def test_degenerate_eigenspace():
    """B must be diagonalized within a degenerate eigenspace of A."""

    A = np.diag([2.0, 2.0, 3.0])

    B = np.array([
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 0.0, 4.0],
    ])

    result = simultaneous_diagonalize(A, B)

    assert len(result["degenerate_eigenspace_groups"]) == 2
    assert np.allclose(result["reconstructed_A"], A)
    assert np.allclose(result["reconstructed_B"], B)


def test_non_commuting_matrices_are_rejected():
    """Non-commuting Hermitian matrices must not be accepted."""

    A = np.array([
        [1.0, 0.0],
        [0.0, 2.0],
    ])

    B = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])

    with pytest.raises(ValueError, match="do not commute"):
        simultaneous_diagonalize(A, B)


def test_non_hermitian_matrix_is_rejected():
    """The implementation is specifically for Hermitian matrices."""

    A = np.array([
        [1.0, 2.0],
        [0.0, 3.0],
    ])

    B = np.eye(2)

    with pytest.raises(ValueError, match="not Hermitian"):
        simultaneous_diagonalize(A, B)


def test_different_matrix_dimensions_are_rejected():
    """Both matrices must have identical dimensions."""

    A = np.eye(2)
    B = np.eye(3)

    with pytest.raises(ValueError):
        simultaneous_diagonalize(A, B)


def test_common_basis_is_orthonormal():
    """The common eigenvector matrix must be unitary."""

    A = np.diag([1.0, 2.0, 3.0])
    B = np.diag([4.0, 5.0, 6.0])

    result = simultaneous_diagonalize(A, B)

    P = result["P"]

    assert np.allclose(
        P.conj().T @ P,
        np.eye(3),
    )


def test_reconstruction_errors_are_small():
    """Both matrices must be reconstructed accurately."""

    A = np.diag([1.0, 2.0])
    B = np.diag([3.0, 4.0])

    result = simultaneous_diagonalize(A, B)

    assert result["normalized_reconstruction_error_A"] < 1e-12
    assert result["normalized_reconstruction_error_B"] < 1e-12


def test_invalid_tolerance():
    """Negative tolerances must be rejected."""

    with pytest.raises(ValueError):
        simultaneous_diagonalize(
            np.eye(2),
            np.eye(2),
            tolerance=-1.0,
        )


def test_near_degenerate_noncommuting_matrices_are_not_accepted():
    """A broad degeneracy tolerance must not hide noncommutation."""

    A = np.diag([2.0, 2.00000001])

    B = np.array([
        [1.0, 1.0],
        [1.0, 2.0],
    ])

    with pytest.raises(ValueError, match="do not commute"):
        simultaneous_diagonalize(
            A,
            B,
            tolerance=1e-12,
            degeneracy_tolerance=1e-7,
        )


def test_near_degenerate_commuting_matrices_preserve_A():
    """Nearby distinct eigenvalues must not be mixed unnecessarily."""

    A = np.diag([2.0, 2.00000001])
    B = np.diag([3.0, 4.0])

    result = simultaneous_diagonalize(
        A,
        B,
        degeneracy_tolerance=1e-7,
    )

    assert result["is_simultaneously_diagonalizable"]

    assert np.allclose(result["reconstructed_A"], A)
    assert np.allclose(result["reconstructed_B"], B)

    # The original basis should be retained for this case.
    assert not any(result["group_basis_rotations"])


def test_small_scale_commutator_is_detected():
    """Commutator checking must remain meaningful at small scales."""

    A = 1e-12 * np.diag([1.0, 2.0])

    B = 1e-12 * np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])

    with pytest.raises(ValueError, match="do not commute"):
        simultaneous_diagonalize(A, B)


def test_common_basis_verification_flags():
    """Successful output must satisfy all numerical verification checks."""

    A = np.diag([2.0, 2.0, 3.0])

    B = np.array([
        [1.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 0.0, 4.0],
    ])

    result = simultaneous_diagonalize(A, B)

    assert result["is_simultaneously_diagonalizable"]
    assert result["reconstruction_valid"]
    assert result["orthogonality_valid"]

    assert result["normalized_reconstruction_error_A"] <= result["tolerance"]
    assert result["normalized_reconstruction_error_B"] <= result["tolerance"]
    assert result["orthogonality_error"] <= result["tolerance"]


def test_large_scale_commutator_does_not_overflow():
    """Normalized commutation must remain usable at extreme scales."""

    A = 1e200 * np.diag([1.0, 2.0])
    B = 1e200 * np.diag([3.0, 4.0])

    result = simultaneous_diagonalize(A, B)

    assert result["is_simultaneously_diagonalizable"]
    assert result["normalized_commutator"] < 1e-12

    # The physical commutator is zero and remains representable.
    assert result["commutator_representable"]
    assert np.allclose(result["commutator"], 0.0)


def test_unrepresentable_physical_commutator_is_reported():
    """An unrepresentable physical commutator must not corrupt validation."""

    A = 1e200 * np.diag([1.0, 2.0])

    B = 1e200 * np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])

    with pytest.raises(ValueError, match="do not commute"):
        simultaneous_diagonalize(A, B)


def test_small_scale_simultaneous_diagonalization():
    """The algorithm must preserve scale-relative behavior."""

    A = 1e-200 * np.diag([1.0, 2.0])
    B = 1e-200 * np.diag([3.0, 4.0])

    result = simultaneous_diagonalize(A, B)

    assert result["is_simultaneously_diagonalizable"]
    assert result["normalized_reconstruction_error_A"] < 1e-12
    assert result["normalized_reconstruction_error_B"] < 1e-12


def test_nonhermitian_input_above_tolerance_is_rejected():
    """Accepted asymmetry must not disappear from reconstruction errors."""

    A = np.array([
        [2.0, 1e-8],
        [0.0, 3.0],
    ])

    B = np.eye(2)

    with pytest.raises(ValueError, match="not Hermitian"):
        simultaneous_diagonalize(
            A,
            B,
            tolerance=1e-10,
        )


def test_accepted_approximate_hermitian_input_reports_original_error():
    """The original-input Hermiticity error must be exposed."""

    A = np.array([
        [2.0, 1e-14],
        [0.0, 3.0],
    ])

    B = np.eye(2)

    result = simultaneous_diagonalize(
        A,
        B,
        tolerance=1e-12,
    )

    assert result["hermitian_error_A"] > 0.0
    assert result["normalized_reconstruction_error_A"] > 0.0
    assert result["is_simultaneously_diagonalizable"]


def test_large_scale_hermitian_symmetrization_is_finite():
    """Symmetrization must avoid unnecessary overflow at large scales."""

    A = 1e308 * np.eye(2)
    B = 5e307 * np.eye(2)

    result = simultaneous_diagonalize(A, B)

    assert result["is_simultaneously_diagonalizable"]
    assert np.all(np.isfinite(result["reconstructed_A"]))
    assert np.all(np.isfinite(result["reconstructed_B"]))


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_nondiagonal_commuting_matrices_at_extreme_scales(scale):
    """Non-diagonal commuting Hermitian matrices must remain stable."""

    angle = 0.37

    U = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ])

    A = scale * U @ np.diag([1.0, 2.0]) @ U.T
    B = scale * U @ np.diag([3.0, 5.0]) @ U.T

    result = simultaneous_diagonalize(A, B)

    assert result["is_simultaneously_diagonalizable"]
    assert result["reconstruction_valid"]
    assert result["orthogonality_valid"]

    assert result["normalized_reconstruction_error_A"] < 1e-12
    assert result["normalized_reconstruction_error_B"] < 1e-12

    assert np.allclose(
        result["reconstructed_A"] / scale,
        A / scale,
        rtol=1e-12,
        atol=1e-12,
    )

    assert np.allclose(
        result["reconstructed_B"] / scale,
        B / scale,
        rtol=1e-12,
        atol=1e-12,
    )
