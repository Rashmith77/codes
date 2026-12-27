
"""
Matrix functions: powers, exponential, and logarithm.

The implementation uses:
    NumPy for integer matrix powers.
    SciPy for matrix exponential and logarithm.

These are genuine matrix functions, not element-wise operations.
"""

import numbers

import numpy as np
from scipy.linalg import expm, logm

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)


def matrix_power(matrix, exponent):
    """
    Calculate an integer power of a square matrix.

    Parameters
    ----------
    matrix : array-like
        Finite square matrix.

    exponent : int
        Integer exponent, including zero and negative integers.

    Returns
    -------
    numpy.ndarray
        Matrix power A^exponent.
    """

    A = validate_matrix(matrix, square=True)

    # Booleans are integer subclasses in Python, but are not
    # meaningful matrix exponents for this API.
    if isinstance(exponent, (bool, np.bool_)):
        raise ValueError("Exponent must be an integer.")

    if not isinstance(exponent, numbers.Integral):
        raise ValueError("Exponent must be an integer.")

    try:
        # NumPy uses matrix multiplication, not element-wise powers.
        result = np.linalg.matrix_power(A, int(exponent))
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "A negative matrix power requires an invertible matrix."
        ) from error

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Matrix power produced non-finite values."
        )

    return result


def matrix_exponential(matrix):
    """
    Calculate the matrix exponential exp(A).

    Uses SciPy's scaling-and-squaring based matrix exponential
    algorithm rather than applying np.exp element by element.
    """

    A = validate_matrix(matrix, square=True)

    try:
        result = expm(A)
    except (np.linalg.LinAlgError, ValueError) as error:
        raise RuntimeError(
            "Matrix exponential computation failed."
        ) from error

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Matrix exponential produced non-finite values."
        )

    return result


def matrix_logarithm(matrix):
    """
    Calculate the principal matrix logarithm log(A).

    The principal logarithm exists when A is nonsingular and
    has no eigenvalues on the closed negative real axis.

    A scale-relative tolerance is used for numerical domain checks.
    """

    A = validate_matrix(matrix, square=True)

    # Inspect the spectrum before evaluating the logarithm.
    try:
        eigenvalues = np.linalg.eigvals(A)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "Eigenvalue calculation failed while checking "
            "the matrix logarithm domain."
        ) from error

    if not np.all(np.isfinite(eigenvalues)):
        raise FloatingPointError(
            "Eigenvalue calculation produced non-finite values."
        )

    # Use a scale-relative tolerance rather than a fixed
    # absolute threshold.
    spectral_scale = float(np.max(np.abs(eigenvalues)))

    domain_tolerance = (
        np.finfo(float).eps
        * A.shape[0]
        * spectral_scale
        * 100.0
    )

    # Reject numerically singular matrices.
    if np.any(np.abs(eigenvalues) <= domain_tolerance):
        raise ValueError(
            "Matrix logarithm requires a numerically nonsingular matrix."
        )

    # Reject eigenvalues on the closed negative real axis.
    on_negative_real_axis = (
        (np.real(eigenvalues) < -domain_tolerance)
        & (np.abs(np.imag(eigenvalues)) <= domain_tolerance)
    )

    if np.any(on_negative_real_axis):
        raise ValueError(
            "The principal matrix logarithm is undefined because "
            "the spectrum intersects the closed negative real axis."
        )

    # Normalize the overall matrix scale before calling SciPy.
    #
    # For a positive scalar s, the principal matrix logarithm obeys:
    #
    #     log(A) = log(A / s) + log(s) I
    #
    # This identity lets us avoid unnecessarily tiny or huge input
    # magnitudes without changing the mathematical matrix logarithm.
    matrix_scale = float(np.max(np.abs(A)))

    if not np.isfinite(matrix_scale) or matrix_scale == 0.0:
        raise ValueError(
            "Matrix logarithm requires a finite, nonzero matrix scale."
        )

    normalized_matrix = A / matrix_scale

    # Evaluate the principal logarithm of the normalized matrix.
    try:
        normalized_logarithm = logm(normalized_matrix)
    except (np.linalg.LinAlgError, ValueError) as error:
        raise RuntimeError(
            "Matrix logarithm computation failed."
        ) from error

    # Restore the scalar logarithmic contribution.
    result = (
        normalized_logarithm
        + np.log(matrix_scale) * np.eye(A.shape[0])
    )

    if not np.all(np.isfinite(result)):
        raise FloatingPointError(
            "Matrix logarithm produced non-finite values."
        )

    return result
