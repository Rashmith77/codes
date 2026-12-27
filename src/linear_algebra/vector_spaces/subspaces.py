"""
Basis construction for fundamental matrix subspaces.

This module calculates bases for:
1. Column space.
2. Row space.
3. Null space.

RREF identifies pivot and free variables. The original matrix is used
for the column-space basis because row operations can change its columns.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.vector_spaces.row_reduction import (
    reduced_row_echelon_form,
)


def column_space_basis(matrix, tolerance=None):
    """
    Return a basis for the column space of the original matrix.

    Pivot columns are identified using RREF, but the corresponding
    basis vectors are extracted from the original matrix.

    Returns
    -------
    numpy.ndarray
        Matrix whose columns form a basis for Col(A).
    """

    A = validate_matrix(matrix)

    _, pivot_columns = reduced_row_echelon_form(
        A,
        tolerance=tolerance,
    )

    # Preserve the original columns, not the transformed RREF columns.
    if not pivot_columns:
        return np.empty((A.shape[0], 0), dtype=A.dtype)

    return A[:, pivot_columns].copy()


def row_space_basis(matrix, tolerance=None):
    """
    Return a basis for the row space of a matrix.

    The nonzero rows of RREF form a basis for Row(A).

    Returns
    -------
    numpy.ndarray
        Matrix whose rows form a basis for Row(A).
    """

    A = validate_matrix(matrix)

    rref, pivot_columns = reduced_row_echelon_form(
        A,
        tolerance=tolerance,
    )

    # The number of nonzero RREF rows equals the number of pivots.
    rank = len(pivot_columns)

    return rref[:rank, :].copy()


def null_space_basis(matrix, tolerance=None):
    """
    Return a basis for the null space of a matrix.

    Free variables are assigned independent unit values.
    Pivot variables are then calculated from the RREF equations.

    Returns
    -------
    numpy.ndarray
        Each column is a null-space basis vector.

        For a matrix with zero nullity, the result has shape (n, 0).
    """

    A = validate_matrix(matrix)

    rref, pivot_columns = reduced_row_echelon_form(
        A,
        tolerance=tolerance,
    )

    rows, columns = A.shape

    # Every non-pivot column corresponds to a free variable.
    free_columns = [
        column
        for column in range(columns)
        if column not in pivot_columns
    ]

    nullity = len(free_columns)

    # A full-column-rank matrix has only the zero null-space vector.
    if nullity == 0:
        return np.empty((columns, 0), dtype=A.dtype)

    # Allocate one basis vector for each free variable.
    basis = np.zeros(
        (columns, nullity),
        dtype=np.result_type(A.dtype, np.float64),
    )

    for basis_index, free_column in enumerate(free_columns):

        # Set the selected free variable to one.
        basis[free_column, basis_index] = 1.0

        # Set all other free variables to zero.
        # Solve each pivot variable from its RREF equation.
        for pivot_row, pivot_column in enumerate(pivot_columns):

            basis[pivot_column, basis_index] = (
                -rref[pivot_row, free_column]
            )

    return basis


def fundamental_subspaces(matrix, tolerance=None):
    """
    Calculate bases for all four fundamental subspaces.

    Returns a dictionary containing:
    - Column-space basis and dimension.
    - Row-space basis and dimension.
    - Null-space basis and dimension.
    - Left-null-space basis and dimension.

    For complex matrices, the left null space is calculated using
    the null space of the conjugate transpose A.conj().T.
    """

    A = validate_matrix(matrix)

    column_basis = column_space_basis(A, tolerance)
    row_basis = row_space_basis(A, tolerance)
    null_basis = null_space_basis(A, tolerance)
    left_null_basis = left_null_space_basis(A, tolerance)

    return {
        "column_space_basis": column_basis,
        "row_space_basis": row_basis,
        "null_space_basis": null_basis,
        "left_null_space_basis": left_null_basis,
        "column_space_dimension": column_basis.shape[1],
        "row_space_dimension": row_basis.shape[0],
        "null_space_dimension": null_basis.shape[1],
        "left_null_space_dimension": left_null_basis.shape[1],
    }


def left_null_space_basis(matrix, tolerance=None):
    """
    Return a basis for the left null space of a matrix.

    The left null space consists of vectors y satisfying:

        A.conj().T @ y = 0

    This is the null space of the conjugate transpose of A.

    Returns
    -------
    numpy.ndarray
        Each column is a left null-space basis vector.
    """

    A = validate_matrix(matrix)

    # The conjugate transpose is essential for complex matrices.
    conjugate_transpose = A.conj().T

    return null_space_basis(
        conjugate_transpose,
        tolerance=tolerance,
    )
