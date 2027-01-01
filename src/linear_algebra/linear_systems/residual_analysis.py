"""
Residual and backward-error analysis for linear systems.

Supports square and rectangular systems, with either a single
right-hand side or multiple right-hand sides.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_vector_norm,
    stable_matrix_spectral_norm,
)


def _stable_backward_error(
    residual_norm,
    matrix_norm,
    solution_norm,
    rhs_norm,
):
    """
    Calculate normwise backward error using logarithmic scaling.

    eta = ||Ax - b||_2 /
          (||A||_2 ||x||_2 + ||b||_2)
    """

    if residual_norm == 0.0:
        return 0.0

    log_product = (
        np.log(matrix_norm) + np.log(solution_norm)
        if matrix_norm > 0.0 and solution_norm > 0.0
        else -np.inf
    )

    log_rhs = (
        np.log(rhs_norm)
        if rhs_norm > 0.0
        else -np.inf
    )

    largest_log = max(log_product, log_rhs)

    if largest_log == -np.inf:
        return float(np.inf)

    # Stable log-sum-exp calculation prevents denominator overflow.
    log_denominator = largest_log + np.log(
        np.exp(log_product - largest_log)
        + np.exp(log_rhs - largest_log)
    )

    log_error = np.log(residual_norm) - log_denominator

    with np.errstate(over="ignore", under="ignore"):
        backward_error = np.exp(log_error)

    return float(backward_error)


def _validate_solution_and_rhs(A, x, b):
    """
    Validate compatible vector or matrix solution and RHS inputs.
    """

    x = np.asarray(x)
    b = np.asarray(b)

    if x.ndim not in (1, 2) or b.ndim not in (1, 2):
        raise ValueError(
            "x and b must be vectors or two-dimensional matrices."
        )

    if x.ndim != b.ndim:
        raise ValueError(
            "x and b must have matching dimensions."
        )

    if x.shape[0] != A.shape[1]:
        raise ValueError(
            "Solution dimension is incompatible with A."
        )

    if b.shape[0] != A.shape[0]:
        raise ValueError(
            "RHS dimension is incompatible with A."
        )

    if x.ndim == 2:
        if x.shape[1] == 0 or b.shape[1] == 0:
            raise ValueError(
                "Multiple RHS matrices must contain at least one column."
            )

        if x.shape[1] != b.shape[1]:
            raise ValueError(
                "x and b must contain the same number of columns."
            )

    for name, array in (("x", x), ("b", b)):

        if array.dtype.kind not in "iufc":
            raise ValueError(
                f"{name} must contain numeric values."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} must contain finite values."
            )

    return x, b


def _analyze_single_rhs(A, x, b, matrix_norm):
    """
    Calculate residual and backward error for one RHS vector.
    """

    residual = A @ x - b

    if not np.all(np.isfinite(residual)):
        raise FloatingPointError(
            "Residual calculation produced non-finite values."
        )

    residual_norm = stable_vector_norm(residual)
    solution_norm = stable_vector_norm(x)
    rhs_norm = stable_vector_norm(b)

    backward_error = _stable_backward_error(
        residual_norm,
        matrix_norm,
        solution_norm,
        rhs_norm,
    )

    return {
        "residual": residual,
        "residual_norm": residual_norm,
        "matrix_norm_2": matrix_norm,
        "solution_norm_2": solution_norm,
        "rhs_norm_2": rhs_norm,
        "backward_error": backward_error,
    }


def analyze_linear_system_residual(A, x, b):
    """
    Calculate residual and normwise backward error.

    A may be square or rectangular.

    Vector inputs:
        A: (m, n)
        x: (n,)
        b: (m,)

    Multiple RHS inputs:
        A: (m, n)
        X: (n, k)
        B: (m, k)
    """

    A = validate_matrix(A)

    x, b = _validate_solution_and_rhs(A, x, b)

    # All RHS columns share the same coefficient matrix norm.
    matrix_norm = stable_matrix_spectral_norm(A)

    if x.ndim == 1:
        return _analyze_single_rhs(
            A,
            x,
            b,
            matrix_norm,
        )

    # Analyze every RHS independently.
    rhs_diagnostics = []

    for column in range(b.shape[1]):

        diagnostics = _analyze_single_rhs(
            A,
            x[:, column],
            b[:, column],
            matrix_norm,
        )

        rhs_diagnostics.append(diagnostics)

    # Preserve the complete residual matrix for inspection.
    residual_matrix = A @ x - b

    if not np.all(np.isfinite(residual_matrix)):
        raise FloatingPointError(
            "Residual calculation produced non-finite values."
        )

    return {
        "residual": residual_matrix,
        "rhs_diagnostics": rhs_diagnostics,
    }
