
"""
QR matrix decomposition using Householder transformations.

Mathematical convention:
    A = Q @ R

Q has orthonormal columns and R is upper trapezoidal.
"""

import numpy as np
from scipy.linalg import qr

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
)


def qr_decomposition(matrix, mode="reduced"):
    """
    Compute QR decomposition using Householder transformations.

    Parameters
    ----------
    matrix : array-like
        Finite real or complex matrix.

    mode : str
        "reduced" or "complete".

    Returns
    -------
    dict
        Decomposition factors and numerical diagnostics.
    """

    A = validate_matrix(matrix)

    # Translate our public API into SciPy's accepted mode names.
    scipy_mode = {
        "reduced": "economic",
        "complete": "full",
    }.get(mode)

    if scipy_mode is None:
        raise ValueError(
            "mode must be 'reduced' or 'complete'."
        )

    try:
        # Householder transformations provide a numerically
        # stable way to construct an orthonormal basis.
        Q, R = qr(A, mode=scipy_mode)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "QR decomposition failed."
        ) from error

    reconstructed = Q @ R

    reconstruction_error = stable_matrix_spectral_norm(
        reconstructed - A
    )

    matrix_scale = stable_matrix_spectral_norm(A)

    if matrix_scale == 0.0:
        normalized_reconstruction_error = reconstruction_error
    else:
        normalized_reconstruction_error = (
            reconstruction_error / matrix_scale
        )

    # For both reduced and complete QR, Q must have orthonormal columns.
    orthogonality_error = stable_matrix_spectral_norm(
        Q.conj().T @ Q - np.eye(Q.shape[1])
    )

    return {
        "Q": Q,
        "R": R,
        "mode": mode,
        "reconstructed_matrix": reconstructed,
        "reconstruction_error": reconstruction_error,
        "normalized_reconstruction_error": (
            normalized_reconstruction_error
        ),
        "orthogonality_error": orthogonality_error,
    }
