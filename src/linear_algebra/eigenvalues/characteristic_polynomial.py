
"""
Characteristic polynomial calculations.

For a square matrix A, the characteristic polynomial is

    p(lambda) = det(lambda * I - A)

Its roots are the eigenvalues of A.

NumPy computes the coefficients numerically. These coefficients
are floating-point approximations and can become inaccurate for
large or poorly conditioned matrices.
"""

import numpy as np

from src.linear_algebra.eigenvalues.eigenvalue_validation import (
    validate_eigenvalue_matrix,
)


def characteristic_polynomial(matrix):
    """
    Calculate the coefficients of the characteristic polynomial.

    Parameters
    ----------
    matrix : array-like
        A finite, square numerical matrix.

    Returns
    -------
    numpy.ndarray
        Polynomial coefficients in descending powers of lambda.

        For example, [1, -5, 6] represents

            lambda**2 - 5*lambda + 6

    Notes
    -----
    np.poly(matrix) calculates the characteristic polynomial
    using numerical linear algebra.

    The leading coefficient is 1 because the polynomial is monic.
    """

    # Validate the input before performing numerical calculations.
    A = validate_eigenvalue_matrix(matrix)

    # np.poly(A) returns coefficients of det(lambda*I - A),
    # ordered from the highest power to the constant term.
    coefficients = np.poly(A)

    # Reject non-finite results rather than returning corrupted data.
    if not np.all(np.isfinite(coefficients)):
        raise FloatingPointError(
            "Characteristic polynomial produced non-finite coefficients."
        )

    return coefficients
