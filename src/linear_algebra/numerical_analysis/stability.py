
"""
Numerical stability analysis for linear-system solvers.

This module compares Gaussian elimination, Gauss-Jordan elimination,
and LU-based solving on the same linear system.

The comparison includes residuals, forward errors, and backward errors.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.gaussian_elimination import gaussian_elimination
from src.linear_algebra.linear_systems.gauss_jordan import gauss_jordan
from src.linear_algebra.linear_systems.lu_solver import lu_solve
from src.linear_algebra.linear_systems.stable_norms import (
    stable_vector_norm,
)
from src.linear_algebra.linear_systems.residual_analysis import (
    analyze_linear_system_residual,
)
from src.linear_algebra.numerical_analysis.condition_number import (
    matrix_condition_number,
)


def analyze_solver_stability(A, b):
    """
    Compare three numerical methods for solving Ax = b.

    Parameters
    ----------
    A : array_like
        Square coefficient matrix.
    b : array_like
        One-dimensional right-hand-side vector.

    Returns
    -------
    dict
        Reference solution, condition number, and diagnostics for
        each numerical solver.

    Notes
    -----
    The reference solution is computed using numpy.linalg.solve.
    It is a numerical reference, not an exact mathematical solution.
    """

    # Validate the coefficient matrix and require a square system.
    A = validate_matrix(A, name="Coefficient matrix", square=True)

    # Convert the right-hand side into a NumPy array.
    b = np.asarray(b)

    # Ensure that the right-hand side is a valid numerical vector.
    if b.ndim != 1:
        raise ValueError("Right-hand side must be one-dimensional.")

    if b.size != A.shape[0]:
        raise ValueError("Right-hand side dimension must match matrix rows.")

    if b.dtype.kind not in "iufc":
        raise ValueError("Right-hand side must contain numeric values.")

    if not np.all(np.isfinite(b)):
        raise ValueError("Right-hand side must contain finite values.")

    # Preserve a floating-point or complex representation.
    dtype = np.result_type(A.dtype, b.dtype, np.float64)
    A = A.astype(dtype, copy=False)
    b = b.astype(dtype, copy=False)

    # A reference solution is needed to estimate forward error.
    try:
        reference_solution = np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Stability analysis requires a nonsingular matrix."
        ) from exc

    if not np.all(np.isfinite(reference_solution)):
        raise FloatingPointError("Reference solution is non-finite.")

    # Estimate the conditioning of the original problem.
    condition_data = matrix_condition_number(A)

    # Define the algorithms being compared.
    solver_functions = {
        "gaussian_elimination": gaussian_elimination,
        "gauss_jordan": gauss_jordan,
        "lu_solver": lu_solve,
    }

    solver_results = {}

    # Calculate quantities shared by all solver comparisons.
    rhs_norm = stable_vector_norm(b)
    reference_norm = stable_vector_norm(reference_solution)

    for solver_name, solver_function in solver_functions.items():

        # Run one solver on the original system.
        solver_output = solver_function(A, b)
        numerical_solution = np.asarray(solver_output["solution"])

        if not np.all(np.isfinite(numerical_solution)):
            raise FloatingPointError(
                f"{solver_name} produced a non-finite solution."
            )

        # Reuse the shared residual-analysis implementation.
        # It checks residual finiteness and evaluates backward error
        # using logarithmic denominator scaling.
        residual_data = analyze_linear_system_residual(
            A,
            numerical_solution,
            b,
        )

        residual = residual_data["residual"]
        residual_norm = residual_data["residual_norm"]

        # Relative residual measures equation satisfaction.
        if rhs_norm == 0.0:
            relative_residual = (
                0.0 if residual_norm == 0.0 else float("inf")
            )
        else:
            relative_residual = residual_norm / rhs_norm

        # Forward error compares the computed solution with the
        # NumPy numerical reference, not an exact mathematical solution.
        solution_difference = numerical_solution - reference_solution
        forward_error = stable_vector_norm(solution_difference)

        if reference_norm == 0.0:
            relative_forward_error = (
                0.0 if forward_error == 0.0 else float("inf")
            )
        else:
            relative_forward_error = forward_error / reference_norm

        # Use the overflow-resistant backward-error calculation.
        backward_error = residual_data["backward_error"]

        solver_results[solver_name] = {
            "solution": numerical_solution,
            "residual": residual,
            "residual_norm": residual_norm,
            "relative_residual": relative_residual,
            "forward_error": forward_error,
            "relative_forward_error": relative_forward_error,
            "backward_error": backward_error,
        }

    return {
        "matrix": A,
        "rhs": b,
        "reference_solution": reference_solution,
        "condition_number": condition_data["condition_number"],
        "numerical_rank": condition_data["numerical_rank"],
        "solver_results": solver_results,
    }
