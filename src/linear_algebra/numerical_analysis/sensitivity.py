
"""
Sensitivity analysis for linear systems.

We study how the solution of

    A x = b

changes when the input matrix or right-hand side is perturbed.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_vector_norm,
    stable_matrix_spectral_norm,
)


def analyze_solution_sensitivity(A, b, delta_A=None, delta_b=None):
    """
    Analyze the effect of perturbations on a linear-system solution.

    Parameters
    ----------
    A : array-like
        Square coefficient matrix.

    b : array-like
        Right-hand-side vector.

    delta_A : array-like or None
        Perturbation to A.

    delta_b : array-like or None
        Perturbation to b.

    Returns
    -------
    dict
        Original and perturbed solutions with sensitivity measures.
    """

    matrix = validate_matrix(A, square=True)

    rhs = np.asarray(b)

    if rhs.ndim != 1 or rhs.size != matrix.shape[0]:
        raise ValueError("b must be a vector matching the matrix rows.")

    if rhs.dtype.kind not in "iufc":
        raise ValueError("b must contain numeric values.")

    if not np.all(np.isfinite(rhs)):
        raise ValueError("b must contain finite values.")

    dtype = np.result_type(matrix.dtype, rhs.dtype)

    matrix = matrix.astype(dtype, copy=False)
    rhs = rhs.astype(dtype, copy=False)

    if delta_A is None:
        perturbation_A = np.zeros_like(matrix)
    else:
        perturbation_A = validate_matrix(
            delta_A,
            square=True,
        )

        if perturbation_A.shape != matrix.shape:
            raise ValueError("delta_A must have the same shape as A.")

    # Include delta_A in dtype promotion to preserve complex perturbations.
    dtype = np.result_type(dtype, perturbation_A.dtype)

    matrix = matrix.astype(dtype, copy=False)
    rhs = rhs.astype(dtype, copy=False)
    perturbation_A = perturbation_A.astype(dtype, copy=False)

    if delta_b is None:
        perturbation_b = np.zeros_like(rhs)
    else:
        perturbation_b = np.asarray(delta_b)

        if (
            perturbation_b.ndim != 1
            or perturbation_b.shape != rhs.shape
            or perturbation_b.dtype.kind not in "iufc"
            or not np.all(np.isfinite(perturbation_b))
        ):
            raise ValueError(
                "delta_b must be a finite numeric vector matching b."
            )

        dtype = np.result_type(dtype, perturbation_b.dtype)

        matrix = matrix.astype(dtype, copy=False)
        rhs = rhs.astype(dtype, copy=False)
        perturbation_A = perturbation_A.astype(dtype, copy=False)
        perturbation_b = perturbation_b.astype(dtype, copy=False)

    perturbed_matrix = matrix + perturbation_A
    perturbed_rhs = rhs + perturbation_b

    try:
        original_solution = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Original matrix must be nonsingular."
        ) from error

    try:
        perturbed_solution = np.linalg.solve(
            perturbed_matrix,
            perturbed_rhs,
        )
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Perturbed matrix must be nonsingular."
        ) from error

    solution_change = perturbed_solution - original_solution

    original_norm = stable_vector_norm(original_solution)
    change_norm = stable_vector_norm(solution_change)

    if original_norm == 0.0:
        relative_solution_change = (
            0.0 if change_norm == 0.0 else float("inf")
        )
    else:
        relative_solution_change = float(
            change_norm / original_norm
        )

    matrix_norm = stable_matrix_spectral_norm(matrix)
    perturbation_matrix_norm = stable_matrix_spectral_norm(
        perturbation_A
    )

    if matrix_norm == 0.0:
        relative_matrix_perturbation = (
            0.0 if perturbation_matrix_norm == 0.0 else float("inf")
        )
    else:
        relative_matrix_perturbation = float(
            perturbation_matrix_norm / matrix_norm
        )

    rhs_norm = stable_vector_norm(rhs)
    perturbation_rhs_norm = stable_vector_norm(perturbation_b)

    if rhs_norm == 0.0:
        relative_rhs_perturbation = (
            0.0 if perturbation_rhs_norm == 0.0 else float("inf")
        )
    else:
        relative_rhs_perturbation = float(
            perturbation_rhs_norm / rhs_norm
        )

    return {
        "original_solution": original_solution,
        "perturbed_solution": perturbed_solution,
        "solution_change": solution_change,
        "relative_solution_change": relative_solution_change,
        "relative_matrix_perturbation": relative_matrix_perturbation,
        "relative_rhs_perturbation": relative_rhs_perturbation,
    }
