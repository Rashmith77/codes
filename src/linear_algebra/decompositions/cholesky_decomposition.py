import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.stable_norms import stable_matrix_spectral_norm


def cholesky_decomposition(matrix, tolerance=None):
    """Factor a Hermitian positive-definite matrix as A = L @ L.conj().T."""
    A = validate_matrix(matrix, square=True)
    n = A.shape[0]

    tolerance = validate_tolerance(
        tolerance,
        np.finfo(float).eps * n * 100,
    )

    # Normalize before symmetry checks and factorization. This avoids
    # overflow in A + A† and makes the symmetry test scale invariant.
    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        raise ValueError("Matrix must be positive definite.")

    B = A / scale
    hermitian_error = stable_matrix_spectral_norm(B - B.conj().T)

    if hermitian_error > tolerance * stable_matrix_spectral_norm(B):
        raise ValueError("Matrix must be Hermitian.")

    # Symmetrize only the normalized matrix after accepting its error.
    B_hermitian = (B + B.conj().T) / 2

    try:
        L_normalized = np.linalg.cholesky(B_hermitian)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Matrix must be positive definite for Cholesky decomposition."
        ) from error

    # Restore the factor scale: A = scale * B, hence
    # L = sqrt(scale) * L_normalized.
    L = np.sqrt(scale) * L_normalized
    reconstructed = L @ L.conj().T

    # Evaluate reconstruction error in normalized coordinates.
    normalized_reconstruction = L_normalized @ L_normalized.conj().T
    normalized_error = stable_matrix_spectral_norm(
        normalized_reconstruction - B_hermitian
    )
    reconstruction_error = scale * normalized_error

    return {
        "L": L,
        "reconstructed_matrix": reconstructed,
        "hermitian_error": scale * hermitian_error,
        "reconstruction_error": reconstruction_error,
        "is_positive_definite": True,
    }
