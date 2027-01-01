"""
Cholesky-based solvers for real and complex linear systems.

The solver uses the factorization:

    A = L @ L.conj().T

where A is Hermitian positive definite and L is lower triangular.

Both single and multiple right-hand sides are supported.
Previously calculated Cholesky factors can also be reused.
"""

import numpy as np

from src.linear_algebra.decompositions.cholesky_decomposition import (
    cholesky_decomposition,
)
from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)
from src.linear_algebra.linear_systems.residual_analysis import (
    analyze_linear_system_residual,
)


def _validate_rhs(rhs, n):
    """
    Validate a vector or matrix of right-hand sides.

    A vector has shape (n,), while multiple right-hand sides
    are represented by a matrix with shape (n, k).
    """

    rhs = np.asarray(rhs)

    if rhs.ndim not in (1, 2):
        raise ValueError("b must be a vector or a two-dimensional matrix.")

    if rhs.shape[0] != n:
        raise ValueError("A and b dimensions are incompatible.")

    if rhs.ndim == 2 and rhs.shape[1] == 0:
        raise ValueError("B must contain at least one right-hand side.")

    if rhs.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(rhs)):
        raise ValueError("b must contain finite values.")

    return rhs


def _validate_cholesky_factor(L):
    """
    Validate a reusable Cholesky factor.

    The expected factor is lower triangular with a positive
    real diagonal, satisfying A = L @ L.conj().T.
    """

    L = validate_matrix(L, square=True)

    n = L.shape[0]

    # Use a scale-aware tolerance for checking triangular structure.
    scale = float(np.max(np.abs(L)))

    if scale == 0.0:
        raise ValueError("Cholesky factor must be nonsingular.")

    structural_tolerance = (
        np.finfo(float).eps * n * 100 * scale
    )

    # Entries above the diagonal must be zero.
    if np.any(np.abs(np.triu(L, k=1)) > structural_tolerance):
        raise ValueError("L must be lower triangular.")

    diagonal = np.diag(L)

    # Cholesky factors have strictly positive real diagonal entries.
    if np.any(diagonal.real <= 0.0):
        raise ValueError("L must have a positive real diagonal.")

    # Complex Cholesky factors must have a real diagonal.
    if np.any(np.abs(diagonal.imag) > structural_tolerance):
        raise ValueError("L must have a real diagonal.")

    return L


def _forward_substitution(L, rhs):
    """
    Solve L @ Y = rhs using forward substitution.

    Each row is calculated using the previously determined
    solution entries. This works for both vector and matrix RHS.
    """

    n = L.shape[0]

    # Preserve complex arithmetic when either input is complex.
    dtype = np.result_type(L.dtype, rhs.dtype, np.float64)

    Y = np.zeros(rhs.shape, dtype=dtype)

    for row in range(n):

        # Subtract the contribution of previously solved entries.
        known_terms = np.dot(
            L[row, :row],
            Y[:row],
        )

        # Divide by the current diagonal element.
        Y[row] = (
            rhs[row] - known_terms
        ) / L[row, row]

    return Y


def _backward_substitution(L, Y):
    """
    Solve L.conj().T @ X = Y using backward substitution.

    The conjugate transpose is essential for complex Hermitian
    systems. For real matrices, it is simply the transpose.
    """

    U = L.conj().T

    n = U.shape[0]

    dtype = np.result_type(U.dtype, Y.dtype, np.float64)

    X = np.zeros(Y.shape, dtype=dtype)

    for row in range(n - 1, -1, -1):

        # Subtract contributions from already solved entries.
        known_terms = np.dot(
            U[row, row + 1:],
            X[row + 1:],
        )

        # Calculate the current unknown.
        X[row] = (
            Y[row] - known_terms
        ) / U[row, row]

    return X


def cholesky_solve_from_factor(L, b):
    """
    Solve a linear system using an existing Cholesky factor.

    The supplied factor must satisfy:

        A = L @ L.conj().T

    Parameters
    ----------
    L : array-like
        Lower triangular Cholesky factor.
    b : array-like
        Vector with shape (n,) or RHS matrix with shape (n, k).

    Returns
    -------
    ndarray
        Solution vector or solution matrix.

    Notes
    -----
    This function does not repeat the Cholesky factorization.
    It is useful when multiple systems share the same matrix A.
    """

    L = _validate_cholesky_factor(L)

    b = _validate_rhs(b, L.shape[0])

    # First solve L @ Y = b.
    Y = _forward_substitution(L, b)

    # Then solve L.conj().T @ X = Y.
    X = _backward_substitution(L, Y)

    if not np.all(np.isfinite(X)):
        raise FloatingPointError(
            "Cholesky solution contains non-finite values."
        )

    return X


def cholesky_solve(matrix, b, tolerance=None):
    """
    Solve A @ x = b using Cholesky decomposition.

    Supports both a single RHS vector and multiple RHS columns.

    Parameters
    ----------
    matrix : array-like
        Hermitian positive-definite coefficient matrix.
    b : array-like
        RHS vector with shape (n,) or RHS matrix with shape (n, k).
    tolerance : float or None
        Tolerance forwarded to Cholesky decomposition.

    Returns
    -------
    dict
        Cholesky factor, solution and numerical diagnostics.

        For a vector RHS, diagnostics follow the same convention
        as the existing LU solver.

        For multiple RHS, individual diagnostics are returned
        in the rhs_diagnostics list.
    """

    A = validate_matrix(matrix, square=True)

    b = _validate_rhs(b, A.shape[0])

    # Preserve the original system for residual verification.
    A_original = A.copy()
    b_original = b.copy()

    # Factorize the coefficient matrix only once.
    factors = cholesky_decomposition(
        A,
        tolerance=tolerance,
    )

    L = factors["L"]

    # Reuse the calculated factor for the actual solution.
    solution = cholesky_solve_from_factor(L, b)

    if solution.ndim == 1:

        # Use the shared residual and backward-error analyser.
        diagnostics = analyze_linear_system_residual(
            A_original,
            solution,
            b_original,
        )

        return {
            **factors,
            "solution": solution,
            **diagnostics,
        }

    # Calculate diagnostics independently for every RHS column.
    rhs_diagnostics = []

    for column in range(b.shape[1]):

        column_diagnostics = analyze_linear_system_residual(
            A_original,
            solution[:, column],
            b_original[:, column],
        )

        rhs_diagnostics.append(column_diagnostics)

    return {
        **factors,
        "solution": solution,
        "residual": A_original @ solution - b_original,
        "rhs_diagnostics": rhs_diagnostics,
    }


def cholesky_solve_multiple(matrix, B, tolerance=None):
    """
    Explicitly solve a system with multiple right-hand sides.

    Parameters
    ----------
    matrix : array-like
        Hermitian positive-definite coefficient matrix.
    B : array-like
        RHS matrix with shape (n, k).
    tolerance : float or None
        Cholesky decomposition tolerance.

    Returns
    -------
    dict
        Factorization, solution matrix and per-column diagnostics.
    """

    B = np.asarray(B)

    if B.ndim != 2:
        raise ValueError("B must be a two-dimensional matrix.")

    if B.shape[1] == 0:
        raise ValueError("B must contain at least one right-hand side.")

    return cholesky_solve(
        matrix,
        B,
        tolerance=tolerance,
    )
