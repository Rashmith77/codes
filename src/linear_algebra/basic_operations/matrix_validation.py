
"""
Matrix Validation and Standardization
======================================

Purpose
-------
Provides a common validation layer for all linear algebra algorithms.

The module converts compatible inputs into NumPy arrays and checks
their dimensions, numerical types, and finite values.

Both real-valued and complex-valued matrices are supported.
"""

import numpy as np


def validate_matrix(
    matrix,
    name="Matrix",
    square=False,
    allow_empty=False
):
    """
    Validate and standardize a matrix.

    Parameters
    ----------
    matrix : array-like
        Input matrix.

    name : str
        Name used in informative error messages.

    square : bool
        If True, require a square matrix.

    allow_empty : bool
        If False, reject matrices with zero rows or columns.

    Returns
    -------
    numpy.ndarray
        Validated matrix.

    Raises
    ------
    ValueError
        If dimensions or numerical values are invalid.

    TypeError
        If the input cannot be interpreted as a numerical matrix.
    """

    # Convert the input into a NumPy array.
    # This allows lists, tuples, and existing arrays.
    try:
        array = np.asarray(matrix)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{name} must be convertible to a numerical array."
        ) from error

    # A matrix must have exactly two dimensions.
    if array.ndim != 2:
        raise ValueError(
            f"{name} must be two-dimensional."
        )

    # Reject matrices containing no rows or no columns.
    if not allow_empty and 0 in array.shape:
        raise ValueError(
            f"{name} must not be empty."
        )

    # Require a square matrix when an operation needs one.
    if square and array.shape[0] != array.shape[1]:
        raise ValueError(
            f"{name} must be square."
        )

    # Accept real and complex numerical data.
    # Reject strings, objects, and other unsupported data types.
    if array.dtype.kind not in "iufc":
        raise TypeError(
            f"{name} must contain real or complex numerical values."
        )

    # Integer inputs are converted to floating point so that
    # subsequent numerical operations can represent fractions.
    if array.dtype.kind in "iu":
        array = array.astype(np.float64)

    # Floating-point and complex matrices must not contain
    # NaN or infinity because these values invalidate many
    # numerical linear algebra algorithms.
    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{name} must contain only finite numerical values."
        )

    # Return the standardized matrix.
    return array
