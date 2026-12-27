
"""
Validation utilities for eigenvalue computations.

Eigenvalue problems require square, finite numerical matrices.
This module provides a common validation function so that
all eigenvalue algorithms use consistent input requirements.
"""

import numpy as np


def validate_eigenvalue_matrix(matrix, name="Matrix"):
    """
    Validate and convert a matrix for eigenvalue calculations.

    Parameters
    ----------
    matrix : array-like
        Input square matrix.
    name : str
        Name used in validation error messages.

    Returns
    -------
    numpy.ndarray
        Validated matrix with a numerical floating-point dtype.

    Raises
    ------
    ValueError
        If the input is not square, is empty, or contains
        non-finite values.
    TypeError
        If the input does not contain numerical values.
    """

    # Convert the input into a NumPy array for numerical operations.
    array = np.asarray(matrix)

    # Eigenvalue problems are defined here only for square matrices.
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix.")

    rows, columns = array.shape

    if rows == 0 or columns == 0:
        raise ValueError(f"{name} must not be empty.")

    if rows != columns:
        raise ValueError(f"{name} must be square.")

    # Accept integer, floating-point and complex numerical data.
    if array.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain numerical values.")

    # Integer matrices are converted to floating point.
    # Complex matrices retain their complex representation.
    if array.dtype.kind in "iu":
        array = array.astype(np.float64)

    # Reject NaN and infinity because they invalidate
    # standard numerical eigenvalue algorithms.
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")

    return array
