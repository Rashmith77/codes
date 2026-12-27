"""
Gaussian elimination with partial pivoting.

Solves square, nonsingular systems A x = b.

The algorithm transforms A into an upper triangular matrix
and then uses back substitution to calculate the solution.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.residual_analysis import analyze_linear_system_residual


def gaussian_elimination(A, b, tolerance=None):
    """
    Solve A x = b using Gaussian elimination.

    Parameters
    ----------
    A : array-like
        Square coefficient matrix.
    b : array-like
        Right-hand-side vector.
    tolerance : float or None
        Absolute pivot tolerance.

    Returns
    -------
    dict
        Solution, upper triangular matrix, transformed RHS,
        residual vector, and residual norm.
    """

    A = validate_matrix(A, square=True).copy()
    b = np.asarray(b)

    if b.ndim != 1:
        raise ValueError("b must be a one-dimensional vector.")

    if b.size != A.shape[0]:
        raise ValueError("A and b dimensions are incompatible.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain finite values.")

    dtype = np.result_type(A.dtype, b.dtype, np.float64)
    A = A.astype(dtype)
    b = b.astype(dtype)

    # Preserve the original system for residual verification.
    A_original = A.copy()
    b_original = b.copy()

    n = A.shape[0]

    # Calculate a scale-aware default pivot tolerance.
    # The threshold adapts to the magnitude of the coefficient matrix.
    if tolerance is None:
        matrix_scale = float(np.max(np.abs(A)))
        default_tolerance = (
            np.finfo(float).eps * n * matrix_scale
        )
    else:
        default_tolerance = None

    # Apply the shared validation rules to the tolerance.
    tol = validate_tolerance(
        tolerance,
        default_tolerance=default_tolerance,
    )

    # Forward elimination with partial pivoting.
    for column in range(n):

        # Find the largest available pivot in this column.
        pivot_row = column + np.argmax(
            np.abs(A[column:, column])
        )

        if abs(A[pivot_row, column]) <= tol:
            raise np.linalg.LinAlgError(
                "Matrix is singular or numerically singular."
            )

        # Swap rows in both A and b.
        if pivot_row != column:
            A[[column, pivot_row]] = A[[pivot_row, column]]
            b[[column, pivot_row]] = b[[pivot_row, column]]

        pivot = A[column, column]

        # Eliminate entries below the pivot.
        for row in range(column + 1, n):
            factor = A[row, column] / pivot

            A[row, column:] -= factor * A[column, column:]
            b[row] -= factor * b[column]

            A[row, column] = 0.0

    # Back substitution.
    x = np.zeros(n, dtype=dtype)

    for row in range(n - 1, -1, -1):
        remaining = np.dot(A[row, row + 1:], x[row + 1:])

        x[row] = (
            b[row] - remaining
        ) / A[row, row]

    # Evaluate the solution against the original system and quantify
    # its normwise backward error.
    diagnostics = analyze_linear_system_residual(A_original, x, b_original)

    return {
        "solution": x,
        "upper_triangular_matrix": A,
        "transformed_rhs": b,
        "residual": diagnostics["residual"],
        "residual_norm": diagnostics["residual_norm"],
        "matrix_norm_2": diagnostics["matrix_norm_2"],
        "solution_norm_2": diagnostics["solution_norm_2"],
        "rhs_norm_2": diagnostics["rhs_norm_2"],
        "backward_error": diagnostics["backward_error"],
    }
