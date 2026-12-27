"""
Gauss-Jordan elimination for solving linear systems.

The augmented matrix [A | b] is transformed into reduced
row echelon form using partial pivoting.

This implementation handles systems with a unique solution.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.residual_analysis import analyze_linear_system_residual


def gauss_jordan(A, b, tolerance=None):
    """
    Solve a square system A x = b using Gauss-Jordan elimination.

    Returns
    -------
    dict
        Solution, reduced augmented matrix, and residual information.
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

    # Construct the augmented matrix [A | b].
    augmented = np.column_stack((A, b))

    # Gauss-Jordan elimination.
    for column in range(n):

        # Select the largest available pivot.
        pivot_row = column + np.argmax(
            np.abs(augmented[column:, column])
        )

        if abs(augmented[pivot_row, column]) <= tol:
            raise np.linalg.LinAlgError(
                "Matrix is singular or numerically singular."
            )

        # Swap the selected pivot row into position.
        if pivot_row != column:
            augmented[[column, pivot_row]] = (
                augmented[[pivot_row, column]]
            )

        # Normalize the pivot row.
        augmented[column, :] /= augmented[column, column]

        # Eliminate the pivot column from every other row.
        for row in range(n):

            if row == column:
                continue

            factor = augmented[row, column]

            augmented[row, :] -= factor * augmented[column, :]

            augmented[row, column] = 0.0

        # Restore the exact mathematical pivot value.
        augmented[column, column] = 1.0

    # Extract the solution from the augmented matrix.
    solution = augmented[:, -1].copy()

    # Evaluate the solution against the original system and quantify
    # its normwise backward error.
    diagnostics = analyze_linear_system_residual(
        A_original, solution, b_original
    )

    return {
        "solution": solution,
        "reduced_augmented_matrix": augmented,
        "residual": diagnostics["residual"],
        "residual_norm": diagnostics["residual_norm"],
        "matrix_norm_2": diagnostics["matrix_norm_2"],
        "solution_norm_2": diagnostics["solution_norm_2"],
        "rhs_norm_2": diagnostics["rhs_norm_2"],
        "backward_error": diagnostics["backward_error"],
    }
