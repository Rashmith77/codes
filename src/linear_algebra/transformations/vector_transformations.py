"""
Active vector transformations and passive coordinate transformations.

Active transformation:
    v_transformed = M @ v

Passive basis change:
    coordinates_new = solve(P, coordinates_old)

These operations have different meanings and are deliberately
implemented as separate functions.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.stable_norms import stable_vector_norm
from src.linear_algebra.transformations.transformation_validation import (
    validate_change_of_basis,
    validate_vector,
)


def apply_linear_transformation(matrix, vector):
    """
    Actively transform a vector using v' = M v.

    M need not be square. Therefore this function also supports
    transformations between vector spaces of different dimensions.
    """
    M = validate_matrix(matrix, name="Transformation matrix")
    v = validate_vector(vector, dimension=M.shape[1])

    transformed = M @ v

    return {
        "original_vector": v,
        "transformation_matrix": M,
        "transformed_vector": transformed,
        "original_norm": stable_vector_norm(v),
        "transformed_norm": stable_vector_norm(transformed),
        "norm_preserved": bool(
            np.isclose(
                stable_vector_norm(v),
                stable_vector_norm(transformed),
                rtol=1e-10,
                atol=1e-12,
            )
        ),
    }


def change_vector_coordinates(vector, basis_matrix, tolerance=None):
    """
    Passively change vector coordinates from an old basis to a new basis.

    Convention:
        v_old = P @ v_new

    Therefore:
        v_new = solve(P, v_old)

    Columns of P are the new basis vectors expressed in old coordinates.
    """
    validation = validate_change_of_basis(basis_matrix, tolerance)
    P = validation["matrix"]

    v_old = validate_vector(
        vector,
        dimension=P.shape[0],
        name="Old-basis coordinates",
    )

    v_new = np.linalg.solve(P, v_old)
    reconstructed = P @ v_new

    residual = stable_vector_norm(reconstructed - v_old)
    scale = max(stable_vector_norm(v_old), np.finfo(float).tiny)

    return {
        "old_coordinates": v_old,
        "new_coordinates": v_new,
        "basis_matrix": P,
        "reconstructed_old_coordinates": reconstructed,
        "reconstruction_error": residual,
        "normalized_reconstruction_error": residual / scale,
        "basis_condition_number": validation["condition_number"],
    }


def transform_vector_basis(vector, basis_matrix, tolerance=None):
    """
    Transform new-basis coordinates back into old-basis coordinates.

    This is the inverse coordinate operation:
        v_old = P @ v_new
    """
    validation = validate_change_of_basis(basis_matrix, tolerance)
    P = validation["matrix"]

    v_new = validate_vector(
        vector,
        dimension=P.shape[1],
        name="New-basis coordinates",
    )

    v_old = P @ v_new

    return {
        "new_coordinates": v_new,
        "old_coordinates": v_old,
        "basis_matrix": P,
        "basis_condition_number": validation["condition_number"],
    }
