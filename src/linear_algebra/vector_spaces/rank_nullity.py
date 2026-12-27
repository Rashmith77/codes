"""
Rank and nullity calculations for real and complex matrices.

Rank is the dimension of the column space.
Nullity is the dimension of the null space.

Two approaches are provided:
1. Pivot-based rank using reduced row echelon form.
2. SVD-based numerical rank using singular values.

The SVD method is generally preferable for numerical analysis.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.vector_spaces.row_reduction import (
    reduced_row_echelon_form,
)


def matrix_rank_rref(matrix, tolerance=None):
    """
    Calculate matrix rank using the pivot columns of RREF.

    Parameters
    ----------
    matrix : array-like
        Input matrix.
    tolerance : float or None
        Absolute pivot tolerance.

    Returns
    -------
    int
        Number of pivots.
    """

    A = validate_matrix(matrix)

    _, pivot_columns = reduced_row_echelon_form(
        A,
        tolerance=tolerance,
    )

    return len(pivot_columns)


def matrix_rank_svd(matrix, tolerance=None):
    """
    Calculate numerical matrix rank using singular values.

    Singular values smaller than or equal to the threshold
    are treated as numerical zero.

    Parameters
    ----------
    matrix : array-like
        Input matrix.
    tolerance : float or None
        Absolute singular-value threshold.

    Returns
    -------
    int
        Numerical rank.
    """

    A = validate_matrix(matrix)

    singular_values = np.linalg.svd(
        A,
        compute_uv=False,
    )

    if tolerance is None:
        if singular_values.size == 0:
            return 0

        # Standard scale-aware default threshold.
        threshold = (
            max(A.shape)
            * np.finfo(float).eps
            * singular_values[0]
        )
    else:
        if not np.isscalar(tolerance) or not np.isfinite(tolerance):
            raise ValueError("Tolerance must be a finite scalar.")

        if tolerance < 0:
            raise ValueError("Tolerance cannot be negative.")

        threshold = float(tolerance)

    return int(np.count_nonzero(singular_values > threshold))


def matrix_nullity(matrix, tolerance=None, method="svd"):
    """
    Calculate matrix nullity using the rank-nullity theorem.

    Nullity = number of columns - rank.

    Parameters
    ----------
    matrix : array-like
        Input matrix.
    tolerance : float or None
        Numerical tolerance.
    method : {"svd", "rref"}
        Rank calculation method.

    Returns
    -------
    int
        Dimension of the null space.
    """

    A = validate_matrix(matrix)

    if method == "svd":
        rank = matrix_rank_svd(A, tolerance=tolerance)

    elif method == "rref":
        rank = matrix_rank_rref(A, tolerance=tolerance)

    else:
        raise ValueError("Method must be 'svd' or 'rref'.")

    return A.shape[1] - rank


def rank_nullity_theorem(matrix, tolerance=None, method="svd"):
    """
    Verify the numerical rank-nullity relationship.

    Returns a dictionary containing the matrix dimensions,
    rank, nullity, and theorem verification.
    """

    A = validate_matrix(matrix)

    rank = (
        matrix_rank_svd(A, tolerance)
        if method == "svd"
        else matrix_rank_rref(A, tolerance)
        if method == "rref"
        else None
    )

    if rank is None:
        raise ValueError("Method must be 'svd' or 'rref'.")

    nullity = A.shape[1] - rank

    return {
        "rows": A.shape[0],
        "columns": A.shape[1],
        "rank": rank,
        "nullity": nullity,
        "rank_plus_nullity": rank + nullity,
        "theorem_holds": rank + nullity == A.shape[1],
    }
