import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.stable_norms import stable_matrix_spectral_norm


def orthogonality_error(matrix):
    """Return the spectral norm ||A†A - I||₂.

    The result is infinity if the absolute error is outside the
    representable floating-point range.
    """
    A = validate_matrix(matrix, square=True)
    scale = float(np.max(np.abs(A)))
    n = A.shape[0]

    if scale == 0.0:
        return float(np.sqrt(n))

    # A matrix with entries this large cannot be orthogonal.
    # Avoid forming a Gram matrix that would overflow.
    safe_limit = np.sqrt(np.finfo(float).max / max(n, 1))
    if scale > safe_limit:
        return float("inf")

    gram = A.conj().T @ A
    return stable_matrix_spectral_norm(gram - np.eye(n, dtype=A.dtype))


def _is_unitary_with_tolerance(A, tolerance):
    """Check A†A = I without unsafe scale divisions."""
    scale = float(np.max(np.abs(A)))

    # A unitary matrix cannot contain an entry whose magnitude
    # exceeds one, apart from the explicitly allowed tolerance.
    if scale > 1.0 + tolerance:
        return False

    gram = A.conj().T @ A
    identity = np.eye(A.shape[0], dtype=A.dtype)

    return stable_matrix_spectral_norm(gram - identity) <= tolerance


def is_orthogonal(matrix, tolerance=None):
    """Check whether a real square matrix is orthogonal."""
    A = validate_matrix(matrix, square=True)
    if np.iscomplexobj(A):
        raise ValueError("Use is_unitary() for complex matrices.")

    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * A.shape[0] * 100
    )
    return _is_unitary_with_tolerance(A, tolerance)


def is_unitary(matrix, tolerance=None):
    """Check whether a real or complex square matrix is unitary."""
    A = validate_matrix(matrix, square=True)
    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * A.shape[0] * 100
    )
    return _is_unitary_with_tolerance(A, tolerance)


def orthogonal_inverse(matrix):
    """Return Q.T after verifying that Q is orthogonal."""
    A = validate_matrix(matrix, square=True)
    if np.iscomplexobj(A):
        raise ValueError("Use the conjugate transpose for complex unitary matrices.")
    if not is_orthogonal(A):
        raise ValueError("Matrix is not orthogonal.")
    return A.T


def unitary_inverse(matrix):
    """Return U† after verifying that U is unitary."""
    A = validate_matrix(matrix, square=True)
    if not is_unitary(A):
        raise ValueError("Matrix is not unitary.")
    return A.conj().T
