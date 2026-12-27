import math
import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.stable_norms import stable_matrix_spectral_norm


def hermitian_error(matrix):
    """Calculate ||A - A†||₂."""
    A = validate_matrix(matrix, square=True)
    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        return 0.0
    normalized_error = stable_matrix_spectral_norm(
        A / scale - (A / scale).conj().T
    )
    with np.errstate(over="ignore"):
        return float(scale * normalized_error)


def skew_hermitian_error(matrix):
    """Calculate ||A + A†||₂ with scale-aware arithmetic."""
    A = validate_matrix(matrix, square=True)
    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        return 0.0
    normalized_error = stable_matrix_spectral_norm(
        A / scale + (A / scale).conj().T
    )
    with np.errstate(over="ignore"):
        return float(scale * normalized_error)


def normality_error(matrix):
    """Calculate ||A†A - AA†||₂, returning infinity if unrepresentable."""
    A = validate_matrix(matrix, square=True)
    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        return 0.0

    # Normalize before forming quadratic products. This avoids
    # overflow in A†A and AA† for large, but finite, matrices.
    B = A / scale
    difference = B.conj().T @ B - B @ B.conj().T
    normalized_error = stable_matrix_spectral_norm(difference)

    # A zero normalized commutator remains exactly zero at every
    # representable matrix scale.
    if normalized_error == 0.0:
        return 0.0

    # Restore the original quadratic scale using logarithms.
    # This avoids overflow in intermediate products and divisions.
    log_result = (
        2.0 * math.log(scale) + math.log(normalized_error)
    )
    log_max = math.log(np.finfo(float).max)

    if log_result > log_max:
        return float("inf")

    return float(math.exp(log_result))


def _relative_symmetry_error(A, sign):
    # Normalize before adding or subtracting the adjoint. Direct
    # arithmetic on very large entries can overflow unnecessarily.
    entry_scale = float(np.max(np.abs(A)))
    if entry_scale == 0.0:
        return 0.0

    B = A / entry_scale
    reference = stable_matrix_spectral_norm(B)
    if reference == 0.0:
        return 0.0

    error = stable_matrix_spectral_norm(B + sign * B.conj().T)
    return error / reference


def is_hermitian(matrix, tolerance=None):
    """Check Hermitian symmetry using a relative spectral-norm error."""
    A = validate_matrix(matrix, square=True)
    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * A.shape[0] * 100
    )
    return _relative_symmetry_error(A, -1) <= tolerance


def is_skew_hermitian(matrix, tolerance=None):
    """Check skew-Hermitian symmetry using a relative error."""
    A = validate_matrix(matrix, square=True)
    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * A.shape[0] * 100
    )
    return _relative_symmetry_error(A, 1) <= tolerance


def is_normal(matrix, tolerance=None):
    """Check normality using a dimensionless, scale-invariant commutator."""
    A = validate_matrix(matrix, square=True)
    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * A.shape[0] * 100
    )

    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        return True

    B = A / scale
    difference = B.conj().T @ B - B @ B.conj().T
    error = stable_matrix_spectral_norm(difference)
    reference = stable_matrix_spectral_norm(B)

    return error <= tolerance * reference * reference
