
"""
Numerical matrix diagonalization.

For a diagonalizable matrix A, this module attempts to construct

    A = P @ D @ P_inverse

where P contains linearly independent eigenvectors and D contains
the corresponding eigenvalues.

The implementation distinguishes numerical rank, eigenvector
conditioning, eigenpair residuals, and reconstruction accuracy.

A full-rank eigenvector matrix alone is not sufficient to guarantee
a reliable floating-point diagonalization.
"""

import numpy as np

from src.linear_algebra.eigenvalues.eigenvalue_solver import (
    eigenvalue_decomposition,
)
from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)
from src.linear_algebra.linear_systems.numerical_validation import (
    validate_tolerance,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
    stable_vector_norm,
)


def _relative_error(error_norm, reference_norm):
    """Calculate a scale-aware error without dividing by zero."""

    if reference_norm == 0.0:
        return float(error_norm)

    return float(error_norm / reference_norm)


def _safe_condition_number(largest, smallest):
    """Calculate a singular-value condition number safely."""

    if smallest == 0.0:
        return float("inf")

    # Overflow here means the condition number exceeds the
    # representable floating-point range, so report infinity.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        value = np.float64(largest) / np.float64(smallest)

    return float(value) if np.isfinite(value) else float("inf")


def diagonalize_matrix(
    matrix,
    tolerance=None,
    hermitian=None,
    reconstruction_tolerance=None,
):
    """
    Attempt a numerically verified diagonalization of a matrix.

    Parameters
    ----------
    matrix : array-like
        Finite square numerical matrix.

    tolerance : float or None
        Singular-value threshold used to determine the numerical
        rank of the eigenvector matrix P.

    hermitian : bool or None
        Solver selection passed to eigenvalue_decomposition.

    reconstruction_tolerance : float or None
        Maximum accepted normalized reconstruction error and
        normalized eigenvector-matrix residual.

    Returns
    -------
    dict
        Numerical diagonalization result and diagnostic information.

    Notes
    -----
    Numerical diagonalizability is not an exact symbolic property.
    It depends on floating-point precision and the selected tolerances.

    The eigenvector matrix condition number indicates sensitivity:
    a large value means small numerical errors can produce large
    changes in the computed eigenvector coordinates.
    """

    # Use the common eigenvalue validation routine so that this
    # module follows the same input rules as the eigensolver.
    A = validate_eigenvalue_matrix(matrix)

    # Obtain eigenvalues and right eigenvectors.
    eigen_result = eigenvalue_decomposition(
        A,
        hermitian=hermitian,
    )

    eigenvalues = eigen_result["eigenvalues"]
    eigenvectors = eigen_result["eigenvectors"]

    # Eigenvectors are stored as columns.
    P = eigenvectors
    D = np.diag(eigenvalues)

    matrix_size = A.shape[0]

    # Compute singular values to assess numerical independence.
    try:
        singular_values = np.linalg.svd(
            P,
            compute_uv=False,
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "SVD failed while checking eigenvector independence."
        ) from error

    largest_singular_value = float(singular_values[0])
    smallest_singular_value = float(singular_values[-1])

    # Standard floating-point numerical-rank threshold.
    default_rank_tolerance = (
        np.finfo(float).eps
        * max(P.shape)
        * largest_singular_value
    )

    rank_tolerance = validate_tolerance(
        tolerance,
        default_rank_tolerance,
        name="tolerance",
    )

    # Reconstruction and eigenpair accuracy have a separate
    # tolerance; they must not be confused with the rank threshold.
    default_reconstruction_tolerance = (
        np.finfo(float).eps * matrix_size * 1000.0
    )

    reconstruction_tolerance = validate_tolerance(
        reconstruction_tolerance,
        default_reconstruction_tolerance,
        name="reconstruction_tolerance",
    )

    numerical_rank = int(
        np.count_nonzero(singular_values > rank_tolerance)
    )

    condition_number = _safe_condition_number(
        largest_singular_value,
        smallest_singular_value,
    )

    # If the eigenvectors are numerically dependent, no reliable
    # inverse or diagonalization can be constructed.
    if numerical_rank < matrix_size:
        return {
            "is_diagonalizable": False,
            "has_full_numerical_rank": False,
            "reconstruction_valid": False,
            "eigenpair_residual_valid": False,
            "reason": (
                "The eigenvector matrix does not have full "
                "numerical rank under the selected tolerance."
            ),
            "eigenvalues": eigenvalues,
            "eigenvectors": eigenvectors,
            "P": P,
            "D": D,
            "P_inverse": None,
            "reconstructed_matrix": None,
            "numerical_rank": numerical_rank,
            "singular_values": singular_values,
            "tolerance": rank_tolerance,
            "reconstruction_tolerance": reconstruction_tolerance,
            "condition_number": condition_number,
            "is_ill_conditioned": not np.isfinite(condition_number)
            or condition_number > 1.0 / np.sqrt(np.finfo(float).eps),
            "eigenpair_residual": None,
            "eigenpair_residual_norm": None,
            "normalized_eigenpair_residual": None,
            "reconstruction_error": None,
            "normalized_reconstruction_error": None,
        }

    # Invert the eigenvector matrix.
    try:
        P_inverse = np.linalg.inv(P)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "Eigenvector matrix inversion failed."
        ) from error

    if not np.all(np.isfinite(P_inverse)):
        raise FloatingPointError(
            "Eigenvector matrix inversion produced non-finite values."
        )

    # Construct the diagonalization.
    try:
        reconstructed_matrix = P @ D @ P_inverse
    except (FloatingPointError, ValueError) as error:
        raise RuntimeError(
            "Matrix reconstruction failed."
        ) from error

    if not np.all(np.isfinite(reconstructed_matrix)):
        raise FloatingPointError(
            "Matrix reconstruction produced non-finite values."
        )

    # Verify A = P D P_inverse.
    reconstruction_difference = reconstructed_matrix - A

    reconstruction_error = stable_matrix_spectral_norm(
        reconstruction_difference
    )

    original_matrix_norm = stable_matrix_spectral_norm(A)

    normalized_reconstruction_error = _relative_error(
        reconstruction_error,
        original_matrix_norm,
    )

    # Independently verify the matrix eigenvector equation:
    #
    #                 A P = P D
    #
    # This checks all eigenvectors together rather than relying
    # only on individual residuals returned by the eigensolver.
    eigenpair_residual = A @ P - P @ D

    if not np.all(np.isfinite(eigenpair_residual)):
        raise FloatingPointError(
            "Eigenvector matrix residual calculation overflowed."
        )

    eigenpair_residual_norm = stable_matrix_spectral_norm(
        eigenpair_residual
    )

    # Normalize using the scales of A, D and P. Dividing the
    # matrix residual by the largest scale first reduces the
    # risk of overflow in the normalization denominator.
    matrix_scale = max(
        original_matrix_norm,
        stable_matrix_spectral_norm(D),
    )

    eigenvector_norm = stable_matrix_spectral_norm(P)

    if matrix_scale == 0.0 or eigenvector_norm == 0.0:
        normalized_eigenpair_residual = float(
            eigenpair_residual_norm
        )
    else:
        normalized_eigenpair_residual = float(
            (eigenpair_residual_norm / matrix_scale)
            / eigenvector_norm
        )

    reconstruction_valid = (
        np.isfinite(normalized_reconstruction_error)
        and normalized_reconstruction_error
        <= reconstruction_tolerance
    )

    eigenpair_residual_valid = (
        np.isfinite(normalized_eigenpair_residual)
        and normalized_eigenpair_residual
        <= reconstruction_tolerance
    )

    has_full_numerical_rank = numerical_rank == matrix_size

    # Overall acceptance requires full numerical rank and
    # independently verified eigenpair and reconstruction accuracy.
    is_diagonalizable = (
        has_full_numerical_rank
        and reconstruction_valid
        and eigenpair_residual_valid
    )

    if is_diagonalizable:
        reason = (
            "The eigenvector matrix has full numerical rank and "
            "both eigenpair and reconstruction checks passed."
        )
    elif not eigenpair_residual_valid:
        reason = (
            "The eigenvector matrix has full numerical rank, "
            "but the eigenpair residual exceeds the tolerance."
        )
    else:
        reason = (
            "The eigenvector matrix has full numerical rank, "
            "but reconstruction accuracy is insufficient."
        )

    return {
        "is_diagonalizable": is_diagonalizable,
        "has_full_numerical_rank": has_full_numerical_rank,
        "reconstruction_valid": reconstruction_valid,
        "eigenpair_residual_valid": eigenpair_residual_valid,
        "reason": reason,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "P": P,
        "D": D,
        "P_inverse": P_inverse,
        "reconstructed_matrix": reconstructed_matrix,
        "numerical_rank": numerical_rank,
        "singular_values": singular_values,
        "tolerance": rank_tolerance,
        "reconstruction_tolerance": reconstruction_tolerance,
        "condition_number": condition_number,
        "is_ill_conditioned": (
            not np.isfinite(condition_number)
            or condition_number
            > 1.0 / np.sqrt(np.finfo(float).eps)
        ),
        "eigenpair_residual": eigenpair_residual,
        "eigenpair_residual_norm": eigenpair_residual_norm,
        "normalized_eigenpair_residual": (
            normalized_eigenpair_residual
        ),
        "reconstruction_error": reconstruction_error,
        "normalized_reconstruction_error": (
            normalized_reconstruction_error
        ),
    }
