"""
LU decomposition and LU-based linear system solver.

The factorization uses partial pivoting:

    P @ A = L @ U

where:
- P is a permutation matrix.
- L is a unit lower triangular matrix.
- U is an upper triangular matrix.

The solver uses forward and backward substitution.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.residual_analysis import analyze_linear_system_residual


def lu_decomposition(matrix, tolerance=None):
    """
    Calculate the LU factorization with partial pivoting.

    Parameters
    ----------
    matrix : array-like
        Square coefficient matrix.
    tolerance : float or None
        Absolute pivot tolerance.

    Returns
    -------
    dict
        Permutation matrix P, lower triangular matrix L,
        upper triangular matrix U, and pivot information.
    """

    A = validate_matrix(matrix, square=True).copy()

    # Preserve floating-point or complex arithmetic.
    A = A.astype(np.result_type(A.dtype, np.float64))

    n = A.shape[0]

    # Initialize the three factorization matrices.
    U = A.copy()
    L = np.eye(n, dtype=A.dtype)
    P = np.eye(n, dtype=A.dtype)

    # Determine the numerical pivot threshold.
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

    # Doolittle LU elimination with partial pivoting.
    for column in range(n):

        # Choose the largest available pivot.
        pivot_row = column + np.argmax(
            np.abs(U[column:, column])
        )

        if abs(U[pivot_row, column]) <= tol:
            raise np.linalg.LinAlgError(
                "Matrix is singular or numerically singular."
            )

        # Apply row exchanges consistently to P, L and U.
        if pivot_row != column:

            U[[column, pivot_row], :] = (
                U[[pivot_row, column], :]
            )

            P[[column, pivot_row], :] = (
                P[[pivot_row, column], :]
            )

            # Only previously calculated columns of L are swapped.
            # These entries store the elimination multipliers.
            if column > 0:
                L[[column, pivot_row], :column] = (
                    L[[pivot_row, column], :column]
                )

        # Eliminate entries below the current pivot.
        for row in range(column + 1, n):

            factor = U[row, column] / U[column, column]

            L[row, column] = factor

            U[row, column:] -= factor * U[column, column:]

            U[row, column] = 0.0

    return {
        "P": P,
        "L": L,
        "U": U,
    }


def _forward_substitution(L, b):
    """
    Solve L y = b for a lower triangular matrix L.

    The diagonal of L is assumed to be nonzero.
    """

    n = L.shape[0]
    y = np.zeros(n, dtype=np.result_type(L.dtype, b.dtype))

    for row in range(n):

        known_terms = np.dot(
            L[row, :row],
            y[:row]
        )

        y[row] = (
            b[row] - known_terms
        ) / L[row, row]

    return y


def _backward_substitution(U, y):
    """
    Solve U x = y for an upper triangular matrix U.
    """

    n = U.shape[0]
    x = np.zeros(n, dtype=np.result_type(U.dtype, y.dtype))

    for row in range(n - 1, -1, -1):

        known_terms = np.dot(
            U[row, row + 1:],
            x[row + 1:]
        )

        x[row] = (
            y[row] - known_terms
        ) / U[row, row]

    return x


def _validate_lu_factors(P, L, U):
    """
    Validate the mathematical structure of LU factors.

    The required convention is P @ A = L @ U, where P is a
    permutation matrix, L is unit lower triangular, and U is
    upper triangular with a nonzero diagonal.
    """

    P = validate_matrix(P, square=True)
    L = validate_matrix(L, square=True)
    U = validate_matrix(U, square=True)

    if P.shape != L.shape or L.shape != U.shape:
        raise ValueError("P, L and U must have identical dimensions.")

    n = P.shape[0]

    # A permutation matrix contains exactly one 1 in every row
    # and column, with all remaining entries equal to zero.
    valid_entries = np.logical_or(P == 0, P == 1)

    if not np.all(valid_entries):
        raise ValueError("P must contain only zeros and ones.")

    if not np.all(np.sum(P, axis=0) == 1):
        raise ValueError("Every column of P must contain exactly one 1.")

    if not np.all(np.sum(P, axis=1) == 1):
        raise ValueError("Every row of P must contain exactly one 1.")

    # Structural checks allow tiny floating-point deviations
    # while preserving the expected triangular structure.
    machine_epsilon = np.finfo(float).eps
    structural_factor = machine_epsilon * n

    L_scale = max(1.0, float(np.max(np.abs(L))))
    U_scale = max(1.0, float(np.max(np.abs(U))))

    L_tolerance = structural_factor * L_scale
    U_tolerance = structural_factor * U_scale

    # Entries above the diagonal of L must be zero.
    if np.any(np.abs(np.triu(L, k=1)) > L_tolerance):
        raise ValueError("L must be lower triangular.")

    # The diagonal of L must consist of ones.
    if not np.all(
        np.abs(np.diag(L) - 1.0) <= structural_factor
    ):
        raise ValueError("L must have a unit diagonal.")

    # Entries below the diagonal of U must be zero.
    if np.any(np.abs(np.tril(U, k=-1)) > U_tolerance):
        raise ValueError("U must be upper triangular.")

    # Every diagonal entry of U must be nonzero.
    if np.any(np.diag(U) == 0):
        raise ValueError("U must have a nonzero diagonal.")

    return P, L, U


def lu_solve_from_factors(P, L, U, b):
    """
    Solve A x = b using previously computed LU factors.

    The factors must satisfy P @ A = L @ U.

    The same factorization can be reused for multiple
    right-hand-side vectors.
    """

    P, L, U = _validate_lu_factors(P, L, U)

    b = np.asarray(b)

    if b.ndim != 1:
        raise ValueError("b must be a one-dimensional vector.")

    if b.size != L.shape[0]:
        raise ValueError("b has an incompatible dimension.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain finite values.")

    # Apply the row permutation to the right-hand side.
    permuted_b = P @ b

    # Forward substitution solves L y = P b.
    y = _forward_substitution(L, permuted_b)

    # Backward substitution solves U x = y.
    x = _backward_substitution(U, y)

    return x


def lu_solve(matrix, b, tolerance=None):
    """
    Solve A x = b using LU decomposition with partial pivoting.

    Returns the factorization, solution, and residual information.
    """

    A = validate_matrix(matrix, square=True)

    b = np.asarray(b)

    if b.ndim != 1:
        raise ValueError("b must be a one-dimensional vector.")

    if b.size != A.shape[0]:
        raise ValueError("A and b dimensions are incompatible.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain finite values.")

    # Preserve the original system for residual verification.
    A_original = A.copy()
    b_original = b.copy()

    factors = lu_decomposition(A, tolerance=tolerance)

    solution = lu_solve_from_factors(
        factors["P"],
        factors["L"],
        factors["U"],
        b,
    )

    # Evaluate the solution against the original system and quantify
    # its normwise backward error.
    diagnostics = analyze_linear_system_residual(
        A_original, solution, b_original
    )

    return {
        **factors,
        "solution": solution,
        "residual": diagnostics["residual"],
        "residual_norm": diagnostics["residual_norm"],
        "matrix_norm_2": diagnostics["matrix_norm_2"],
        "solution_norm_2": diagnostics["solution_norm_2"],
        "rhs_norm_2": diagnostics["rhs_norm_2"],
        "backward_error": diagnostics["backward_error"],
    }
