"""
Quadratic and Hermitian form transformations.

For x_old = P x_new:

    x_old† A x_old = x_new† (P† A P) x_new

The transformed form matrix is P† A P.
This is a congruence transformation, not a similarity transformation.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.transformations.transformation_validation import (
    validate_change_of_basis,
)


def transform_quadratic_form(matrix, basis_matrix, tolerance=None):
    """
    Transform a quadratic or Hermitian form into a new basis.

    Returns the transformed matrix and basis conditioning information.
    The independent mathematical verification is performed by tests
    comparing the quadratic-form values in both coordinate systems.
    """
    A = validate_matrix(matrix, name="Form matrix", square=True)
    validation = validate_change_of_basis(basis_matrix, tolerance)
    P = validation["matrix"]

    if A.shape != P.shape:
        raise ValueError(
            "Form matrix and basis matrix must have equal dimensions."
        )

    transformed = P.conj().T @ A @ P

    return {
        "original_form_matrix": A,
        "basis_matrix": P,
        "transformed_form_matrix": transformed,
        "basis_condition_number": validation["condition_number"],
        "tolerance": validation["tolerance"],
    }
