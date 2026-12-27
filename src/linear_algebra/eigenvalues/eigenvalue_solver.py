
"""
Numerical eigenvalue and eigenvector calculations.

General matrices are handled using NumPy's general eigensolver.
Hermitian matrices are handled using the specialized Hermitian
eigensolver.

Eigenvectors are stored as columns of the returned eigenvector
matrix.
"""

import numpy as np

from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_vector_norm,
    stable_matrix_spectral_norm,
)


def eigenvalue_decomposition(matrix, hermitian=None):
    """
    Calculate eigenvalues, eigenvectors, and eigenpair residuals.

    Parameters
    ----------
    matrix : array-like
        A finite, square numerical matrix.

    hermitian : bool or None, optional
        True  : explicitly use the Hermitian eigensolver.
        False : explicitly use the general eigensolver.
        None  : automatically detect Hermitian structure.

    Returns
    -------
    dict
        Eigenvalues, eigenvectors, solver information, and residuals.

    Notes
    -----
    NumPy stores eigenvectors as columns.

    The i-th eigenpair is therefore:

        eigenvalues[i]
        eigenvectors[:, i]

    The normalized residual is:

        ||A v - lambda v||_2
        ---------------------
        (||A||_2 + |lambda|) ||v||_2
    """

    # Validate that the input is a finite square numerical matrix.
    A = validate_eigenvalue_matrix(matrix)

    # Validate the solver-selection option.
    if hermitian is not None and not isinstance(
        hermitian, (bool, np.bool_)
    ):
        raise ValueError("hermitian must be True, False, or None.")

    # Determine whether the matrix satisfies A = A†.
    # Use a scale-aware Hermitian test.
    # np.allclose's default absolute tolerance can incorrectly classify
    # very small non-Hermitian matrices as Hermitian.
    # Scale before subtraction to avoid overflow in A - A†
    # when the original matrix contains very large finite entries.
    matrix_scale = float(np.max(np.abs(A)))

    if matrix_scale == 0.0:
        scaled_A = A
    else:
        scaled_A = A / matrix_scale

    matrix_norm = stable_matrix_spectral_norm(scaled_A)
    hermitian_error = stable_matrix_spectral_norm(
        scaled_A - scaled_A.conj().T
    )

    hermitian_tolerance = (
        np.finfo(float).eps * A.shape[0] * matrix_norm
    )

    is_hermitian = hermitian_error <= hermitian_tolerance

    if hermitian is True and not is_hermitian:
        raise ValueError(
            "The matrix is not Hermitian within the scale-aware "
            "numerical tolerance."
        )

    # Automatically use the specialized solver for Hermitian matrices.
    use_hermitian_solver = (
        is_hermitian if hermitian is None else hermitian
    )

    try:
        if use_hermitian_solver:
            # eigh exploits Hermitian structure and returns real eigenvalues.
            eigenvalues, eigenvectors = np.linalg.eigh(A)
            solver_used = "hermitian"

        else:
            # eig handles general real and complex square matrices.
            eigenvalues, eigenvectors = np.linalg.eig(A)
            solver_used = "general"

    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "The numerical eigensolver failed to converge."
        ) from error

    # Ensure the solver returned finite numerical results.
    if not (
        np.all(np.isfinite(eigenvalues))
        and np.all(np.isfinite(eigenvectors))
    ):
        raise FloatingPointError(
            "The eigensolver produced non-finite results."
        )

    # Calculate the largest matrix entry once. We use it to scale
    # each eigenpair calculation and avoid overflow in the normalized
    # residual denominator.
    matrix_scale = float(np.max(np.abs(A)))

    residuals = []
    residual_norms = []
    normalized_residuals = []

    for index, eigenvalue in enumerate(eigenvalues):

        # NumPy stores each eigenvector in a column.
        eigenvector = eigenvectors[:, index]

        vector_norm = stable_vector_norm(eigenvector)

        # Scale the matrix and eigenvalue by their largest magnitude.
        # This leaves the normalized residual mathematically unchanged.
        scale = max(matrix_scale, float(abs(eigenvalue)))

        if scale == 0.0:
            # This is the zero-matrix eigenpair.
            residual = np.zeros_like(eigenvector)
            residual_norm = 0.0
            normalized_residual = 0.0

        else:
            scaled_matrix = A / scale
            scaled_eigenvalue = eigenvalue / scale

            # Calculate the eigenpair residual in scaled coordinates.
            scaled_residual = (
                scaled_matrix @ eigenvector
                - scaled_eigenvalue * eigenvector
            )

            if not np.all(np.isfinite(scaled_residual)):
                raise FloatingPointError(
                    "Scaled eigenpair residual calculation failed."
                )

            scaled_residual_norm = stable_vector_norm(
                scaled_residual
            )

            # The scaled denominator remains in a safe numerical range.
            scaled_matrix_norm = stable_matrix_spectral_norm(
                scaled_matrix
            )

            denominator = (
                scaled_matrix_norm + abs(scaled_eigenvalue)
            ) * vector_norm

            if denominator == 0.0:
                normalized_residual = scaled_residual_norm
            else:
                normalized_residual = (
                    scaled_residual_norm / denominator
                )

            # Convert the residual back to the original matrix scale.
            # A non-representable residual is reported rather than hidden.
            with np.errstate(over="ignore", invalid="ignore"):
                residual = scaled_residual * scale

            if not np.all(np.isfinite(residual)):
                raise FloatingPointError(
                    "Eigenpair residual exceeds the floating-point range."
                )

            residual_norm = stable_vector_norm(residual)

        residuals.append(residual)
        residual_norms.append(residual_norm)
        normalized_residuals.append(normalized_residual)

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "solver_used": solver_used,
        "is_hermitian": is_hermitian,
        "residuals": np.asarray(residuals),
        "residual_norms": np.asarray(residual_norms),
        "normalized_residuals": np.asarray(normalized_residuals),
    }
