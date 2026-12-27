"""
Similarity transformations of square matrices.

For an invertible basis matrix P:
    A_new = P^(-1) A_old P

The implementation uses a linear solve instead of explicitly
forming P^(-1).
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.stable_norms import stable_matrix_spectral_norm
from src.linear_algebra.transformations.transformation_validation import (
    validate_change_of_basis,
)


def similarity_transform(matrix, basis_matrix, tolerance=None):
    """
    Express a linear operator in a new basis.

    Convention:
        A_new = solve(P, A_old @ P)

    The defining equation P @ A_new = A_old @ P is independently
    checked without explicitly constructing an inverse.
    """
    A = validate_matrix(matrix, name="Operator matrix", square=True)
    validation = validate_change_of_basis(basis_matrix, tolerance)
    P = validation["matrix"]

    if A.shape != P.shape:
        raise ValueError(
            "Operator matrix and basis matrix must have equal dimensions."
        )

    AP = A @ P
    transformed = np.linalg.solve(P, AP)

    left_side = P @ transformed
    error = stable_matrix_spectral_norm(left_side - AP)
    scale = max(
        stable_matrix_spectral_norm(AP),
        np.finfo(float).tiny,
    )

    return {
        "original_matrix": A,
        "basis_matrix": P,
        "transformed_matrix": transformed,
        "reconstructed_product": left_side,
        "expected_product": AP,
        "reconstruction_error": error,
        "normalized_reconstruction_error": error / scale,
        "basis_condition_number": validation["condition_number"],
        "trace_original": np.trace(A),
        "trace_transformed": np.trace(transformed),
        "determinant_original": np.linalg.det(A),
        "determinant_transformed": np.linalg.det(transformed),
        "tolerance": validation["tolerance"],
    }
