"""
Residual and backward-error analysis for linear systems.

Provides reusable numerical diagnostics for computed solutions
of A x = b, including overflow-resistant norm calculations.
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
    Evaluate normwise backward error without forming a large product.

    The denominator is:

        ||A||_2 ||x||_2 + ||b||_2

    Logarithmic scaling avoids overflow in the product and sum.
    """

    if residual_norm == 0.0:
        return 0.0

    # Represent zero denominator terms as negative infinity in
    # logarithmic space.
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

    # If both denominator terms are zero, no finite denominator exists.
    if largest_log == -np.inf:
        return float(np.inf)

    # Stable log-sum-exp calculation:
    # log(exp(a) + exp(b)).
    log_denominator = largest_log + np.log(
        np.exp(log_product - largest_log)
        + np.exp(log_rhs - largest_log)
    )

    log_error = np.log(residual_norm) - log_denominator

    # A backward error smaller than the representable range
    # may underflow to zero, which is acceptable numerically.
    with np.errstate(over="ignore", under="ignore"):
        backward_error = np.exp(log_error)

    return float(backward_error)


def analyze_linear_system_residual(A, x, b):
    """
    Calculate residual and normwise relative backward error.

    Parameters
    ----------
    A : array-like
        Square coefficient matrix.
    x : array-like
        Computed solution vector.
    b : array-like
        Original right-hand-side vector.

    Returns
    -------
    dict
        Residual vector, absolute residual norm, matrix and vector
        norms, and normwise relative backward-error indicator.

    Notes
    -----
    The backward error is:

        eta = ||A x - b||_2 /
              (||A||_2 ||x||_2 + ||b||_2)

    Stable norm calculations and logarithmic denominator evaluation
    reduce avoidable overflow and underflow.
    """

    A = validate_matrix(A, square=True)

    x = np.asarray(x)
    b = np.asarray(b)

    if x.ndim != 1 or b.ndim != 1:
        raise ValueError("x and b must be one-dimensional vectors.")

    if x.size != A.shape[1] or b.size != A.shape[0]:
        raise ValueError("Dimensions of A, x and b are incompatible.")

    if x.dtype.kind not in "iufc":
        raise ValueError("x must contain numeric values.")

    if b.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(x)):
        raise ValueError("x must contain finite values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("b must contain finite values.")

    # Compute the residual against the original system.
    residual = A @ x - b

    if not np.all(np.isfinite(residual)):
        raise FloatingPointError(
            "Residual calculation produced non-finite values."
        )

    residual_norm = stable_vector_norm(residual)

    # The spectral norm measures the maximum amplification
    # of a vector under multiplication by A.
    matrix_norm = stable_matrix_spectral_norm(A)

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
