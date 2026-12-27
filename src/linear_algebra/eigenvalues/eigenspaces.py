
"""
Numerical eigenspace calculations.

The eigenspace associated with lambda is

    E_lambda = Null(A - lambda*I)

This module uses singular value decomposition (SVD) to
calculate a numerical basis for that null space.
"""

import numbers
import numpy as np

from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)
from src.linear_algebra.linear_systems.numerical_validation import (
    validate_tolerance,
)
from src.linear_algebra.linear_systems.stable_norms import (
    stable_matrix_spectral_norm,
)

def eigenspace_basis(matrix, eigenvalue, tolerance=None):
    """
    Calculate a numerical basis for the eigenspace of an eigenvalue.

    Parameters
    ----------
    matrix : array-like
        Finite square matrix.

    eigenvalue : real or complex scalar
        Eigenvalue whose eigenspace is required.

    tolerance : float or None
        Singular-value threshold. If None, a scale-aware default
        is calculated.

    Returns
    -------
    dict
        Basis vectors, geometric multiplicity, singular values,
        and the tolerance used.

    Notes
    -----
    The numerical eigenspace is determined by singular values
    smaller than or equal to the selected threshold.

    Its dimension is therefore tolerance-dependent.
    """

    # Validate the input matrix.
    A = validate_eigenvalue_matrix(matrix)

    # An eigenvalue must be a finite real or complex scalar.
    if (
        isinstance(eigenvalue, (bool, np.bool_))
        or not isinstance(eigenvalue, numbers.Number)
        or not np.isfinite(eigenvalue)
    ):
        raise ValueError("eigenvalue must be a finite numerical scalar.")

    eigenvalue = complex(eigenvalue)

    # Construct A - lambda*I.
    shifted_matrix = A.astype(
        np.result_type(A.dtype, np.complex128), copy=False
    ) - eigenvalue * np.eye(A.shape[0])

    # Full SVD is required so that all right-null-space directions
    # are available, including when the matrix is rank deficient.
    try:
        _, singular_values, Vh = np.linalg.svd(
            shifted_matrix,
            full_matrices=True,
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "SVD failed while calculating the eigenspace."
        ) from error

    # Use the largest singular value to define a scale-aware threshold.
        # The tolerance must be scaled using the original matrix,
    # not the shifted matrix A - lambda*I.
    #
    # Otherwise, an approximate eigenvalue can make the shifted
    # matrix extremely small and produce an unrealistically tiny
    # numerical-rank threshold.
    original_matrix_norm = stable_matrix_spectral_norm(A)

    eigenvalue_scale = max(
        original_matrix_norm,
        abs(eigenvalue),
    )

    default_tolerance = (
        np.finfo(float).eps
        * max(A.shape)
        * eigenvalue_scale
    )
    tolerance = validate_tolerance(
        tolerance,
        default_tolerance,
        name="tolerance",
    )

    # Count singular values that are numerically nonzero.
    numerical_rank = int(np.count_nonzero(
        singular_values > tolerance
    ))

    # The remaining right singular vectors span the numerical null space.
    basis = Vh[numerical_rank:, :].conj().T

    return {
        "eigenvalue": eigenvalue,
        "basis": basis,
        "geometric_multiplicity": basis.shape[1],
        "numerical_rank": numerical_rank,
        "singular_values": singular_values,
        "tolerance": tolerance,
        "shifted_matrix": shifted_matrix,
    }
