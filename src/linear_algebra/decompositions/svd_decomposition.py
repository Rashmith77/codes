
"""
Singular Value Decomposition (SVD).

Mathematical convention:

    A = U @ Sigma @ Vh

where:
    U  contains left singular vectors.
    Sigma contains singular values.
    Vh is the conjugate transpose of V.

The implementation uses NumPy's LAPACK-backed SVD.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
)


def svd_decomposition(matrix, full_matrices=False):
    """
    Compute the singular value decomposition.

    Parameters
    ----------
    matrix : array-like
        Finite real or complex matrix.

    full_matrices : bool
        If False, calculate reduced SVD.
        If True, calculate full SVD.

    Returns
    -------
    dict
        U, singular values, Vh, reconstruction and diagnostics.
    """

    A = validate_matrix(matrix)

    if not isinstance(full_matrices, (bool, np.bool_)):
        raise ValueError("full_matrices must be boolean.")

    try:
        U, singular_values, Vh = np.linalg.svd(
            A,
            full_matrices=full_matrices,
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "SVD failed to converge."
        ) from error

    # Construct the rectangular diagonal singular-value matrix.
    Sigma = np.zeros(
        (U.shape[1], Vh.shape[0]),
        dtype=A.dtype,
    )

    diagonal_size = len(singular_values)

    Sigma[
        np.arange(diagonal_size),
        np.arange(diagonal_size),
    ] = singular_values

    # Reconstruct the original matrix.
    reconstructed = U @ Sigma @ Vh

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

    # Verify orthonormality of the singular-vector bases.
    left_orthogonality_error = stable_matrix_spectral_norm(
        U.conj().T @ U - np.eye(U.shape[1])
    )

    right_orthogonality_error = stable_matrix_spectral_norm(
        Vh @ Vh.conj().T - np.eye(Vh.shape[0])
    )

    # Numerical rank using the standard scale-aware threshold.
    if singular_values.size == 0:
        rank_tolerance = 0.0
        numerical_rank = 0
    else:
        rank_tolerance = (
            max(A.shape)
            * np.finfo(float).eps
            * singular_values[0]
        )

        numerical_rank = int(
            np.count_nonzero(singular_values > rank_tolerance)
        )

    return {
        "U": U,
        "singular_values": singular_values,
        "Sigma": Sigma,
        "Vh": Vh,
        "reconstructed_matrix": reconstructed,
        "reconstruction_error": reconstruction_error,
        "normalized_reconstruction_error": (
            normalized_reconstruction_error
        ),
        "left_orthogonality_error": left_orthogonality_error,
        "right_orthogonality_error": right_orthogonality_error,
        "numerical_rank": numerical_rank,
        "rank_tolerance": rank_tolerance,
        "full_matrices": bool(full_matrices),
    }
