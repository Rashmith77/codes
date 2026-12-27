"""
Row reduction algorithms for real and complex matrices.

This module implements:
1. Row Echelon Form (REF).
2. Reduced Row Echelon Form (RREF).

Partial pivoting is used to improve numerical stability.
The pivot tolerance determines when a numerical value is treated as zero.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix


def _get_tolerance(matrix, tolerance):
    """
    Calculate a scale-aware pivot tolerance.

    The default tolerance depends on machine precision, matrix dimensions,
    and the largest matrix entry.
    """

    if tolerance is not None:
        if not np.isscalar(tolerance) or not np.isfinite(tolerance):
            raise ValueError("Tolerance must be a finite scalar.")

        if tolerance < 0:
            raise ValueError("Tolerance cannot be negative.")

        return float(tolerance)

    if matrix.size == 0:
        return 0.0

    scale = np.max(np.abs(matrix))

    return (
        np.finfo(float).eps
        * max(matrix.shape)
        * scale
    )


def row_echelon_form(matrix, tolerance=None):
    """
    Convert a matrix into Row Echelon Form using Gaussian elimination.

    Partial pivoting selects the largest available pivot in each column.

    Returns
    -------
    echelon_matrix : numpy.ndarray
        Matrix in REF.
    pivot_columns : list[int]
        Column indices containing pivots.
    """

    A = validate_matrix(matrix).copy()

    # Use floating-point arithmetic for stable elimination.
    A = A.astype(np.result_type(A.dtype, np.float64), copy=False)

    rows, columns = A.shape
    tol = _get_tolerance(A, tolerance)

    pivot_columns = []
    pivot_row = 0

    for column in range(columns):

        # Stop when every row has already received a pivot.
        if pivot_row >= rows:
            break

        # Select the largest-magnitude candidate in this column.
        candidate = pivot_row + np.argmax(
            np.abs(A[pivot_row:, column])
        )

        # A sufficiently small candidate is treated as zero.
        if abs(A[candidate, column]) <= tol:
            continue

        # Move the selected pivot into the current pivot row.
        if candidate != pivot_row:
            A[[pivot_row, candidate]] = A[[candidate, pivot_row]]

        pivot = A[pivot_row, column]

        # Eliminate entries below the pivot.
        for row in range(pivot_row + 1, rows):

            factor = A[row, column] / pivot

            A[row, column:] -= factor * A[pivot_row, column:]

            # Remove small round-off residue in the pivot column.
            A[row, column] = 0.0

        pivot_columns.append(column)
        pivot_row += 1

    # Clean up numerical values that should be zero.
    A[np.abs(A) <= tol] = 0.0

    return A, pivot_columns


def reduced_row_echelon_form(matrix, tolerance=None):
    """
    Convert a matrix into Reduced Row Echelon Form using Gauss-Jordan
    elimination with partial pivoting.

    Returns
    -------
    reduced_matrix : numpy.ndarray
        Matrix in RREF.
    pivot_columns : list[int]
        Column indices containing leading ones.
    """

    A = validate_matrix(matrix).copy()

    A = A.astype(np.result_type(A.dtype, np.float64), copy=False)

    rows, columns = A.shape
    tol = _get_tolerance(A, tolerance)

    pivot_columns = []
    pivot_row = 0

    for column in range(columns):

        if pivot_row >= rows:
            break

        # Select the largest available pivot.
        candidate = pivot_row + np.argmax(
            np.abs(A[pivot_row:, column])
        )

        if abs(A[candidate, column]) <= tol:
            continue

        # Swap the candidate row into pivot position.
        if candidate != pivot_row:
            A[[pivot_row, candidate]] = A[[candidate, pivot_row]]

        pivot = A[pivot_row, column]

        # Normalize the pivot so that it becomes exactly one.
        A[pivot_row, :] /= pivot

        # Eliminate the pivot column in every other row.
        for row in range(rows):

            if row == pivot_row:
                continue

            factor = A[row, column]

            A[row, :] -= factor * A[pivot_row, :]

            # Suppress floating-point residue.
            A[row, column] = 0.0

        A[pivot_row, column] = 1.0

        pivot_columns.append(column)
        pivot_row += 1

    # Remove tiny round-off values.
    A[np.abs(A) <= tol] = 0.0

    # Restore exact pivot ones after numerical cleanup.
    for row, column in enumerate(pivot_columns):
        A[row, column] = 1.0

    return A, pivot_columns
