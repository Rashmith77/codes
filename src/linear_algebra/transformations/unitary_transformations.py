"""
Unitary transformations of vectors and linear operators.

Vector/state transformation:
    psi_new = U @ psi

Operator transformation:
    A_new = U† @ A @ U

The two operations are distinct and are exposed separately.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.stable_norms import stable_matrix_spectral_norm
from src.linear_algebra.transformations.transformation_validation import (
    validate_vector,
)
from src.linear_algebra.matrix_properties.orthogonality import is_unitary


def transform_quantum_state(unitary_matrix, state_vector, tolerance=None):
    """
    Actively transform a state vector using |psi'> = U |psi>.

    Norm preservation is checked because unitary evolution preserves
    the inner product and hence the state norm.
    """
    U = validate_matrix(
        unitary_matrix,
        name="Unitary matrix",
        square=True,
    )

    if not is_unitary(U, tolerance=tolerance):
        raise ValueError("Transformation matrix is not unitary.")

    psi = validate_vector(
        state_vector,
        dimension=U.shape[1],
        name="State vector",
    )

    transformed = U @ psi

    original_norm = float(np.linalg.norm(psi))
    transformed_norm = float(np.linalg.norm(transformed))

    return {
        "original_state": psi,
        "unitary_matrix": U,
        "transformed_state": transformed,
        "original_norm": original_norm,
        "transformed_norm": transformed_norm,
        "norm_error": abs(original_norm - transformed_norm),
    }


def unitary_operator_transform(operator, unitary_matrix, tolerance=None):
    """
    Transform an operator using A_new = U† A_old U.

    This is a unitary similarity transformation. It preserves
    eigenvalues, trace, determinant and Hermiticity.
    """
    A = validate_matrix(
        operator,
        name="Operator matrix",
        square=True,
    )

    U = validate_matrix(
        unitary_matrix,
        name="Unitary matrix",
        square=True,
    )

    if A.shape != U.shape:
        raise ValueError(
            "Operator and unitary matrices must have equal dimensions."
        )

    if not is_unitary(U, tolerance=tolerance):
        raise ValueError("Transformation matrix is not unitary.")

    transformed = U.conj().T @ A @ U
    reconstructed = U @ transformed @ U.conj().T

    error = stable_matrix_spectral_norm(reconstructed - A)
    scale = max(
        stable_matrix_spectral_norm(A),
        np.finfo(float).tiny,
    )

    return {
        "original_operator": A,
        "unitary_matrix": U,
        "transformed_operator": transformed,
        "reconstructed_operator": reconstructed,
        "reconstruction_error": error,
        "normalized_reconstruction_error": error / scale,
        "trace_original": np.trace(A),
        "trace_transformed": np.trace(transformed),
        "tolerance": tolerance,
    }
