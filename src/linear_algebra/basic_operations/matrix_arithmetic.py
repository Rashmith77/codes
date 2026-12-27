
"""
Matrix Arithmetic and Basic Operations
=======================================

Purpose
-------
Implements fundamental matrix operations for real and complex
matrices.

The module uses a shared validation function so that all
operations follow consistent input-validation rules.

Numerical implementation
------------------------
NumPy is used for the underlying numerical computations.
Singularity is detected through the matrix factorization
performed by the inversion routine, not by checking whether
the determinant is approximately zero.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import (
    validate_matrix,
)


def matrix_add(A, B):
    """
    Add two matrices of identical dimensions.

    Mathematical definition:
        C = A + B

    Parameters
    ----------
    A, B : array-like
        Matrices with identical shapes.

    Returns
    -------
    numpy.ndarray
        Matrix sum.
    """

    # Validate both inputs before performing arithmetic.
    A = validate_matrix(A, name="Matrix A")
    B = validate_matrix(B, name="Matrix B")

    # Matrix addition is defined only for equal dimensions.
    if A.shape != B.shape:
        raise ValueError("Matrices must have the same dimensions.")

    return A + B


def matrix_subtract(A, B):
    """
    Subtract matrix B from matrix A.

    Mathematical definition:
        C = A - B
    """

    A = validate_matrix(A, name="Matrix A")
    B = validate_matrix(B, name="Matrix B")

    if A.shape != B.shape:
        raise ValueError("Matrices must have the same dimensions.")

    return A - B


def matrix_multiply(A, B):
    """
    Perform standard matrix multiplication.

    Mathematical definition:
        C_ij = sum_k A_ik B_kj

    If A has shape (m, n) and B has shape (n, p),
    the result has shape (m, p).
    """

    A = validate_matrix(A, name="Matrix A")
    B = validate_matrix(B, name="Matrix B")

    # The inner dimensions must agree.
    if A.shape[1] != B.shape[0]:
        raise ValueError("Incompatible matrix dimensions.")

    return A @ B


def scalar_multiply(scalar, A):
    """
    Multiply every element of a matrix by a scalar.

    Mathematical definition:
        C = alpha * A

    Real and complex scalars are supported.
    """

    A = validate_matrix(A, name="Matrix A")

    # A scalar must be a single finite real or complex number.
    if not np.isscalar(scalar):
        raise TypeError("Scalar must be a single numerical value.")

    if not isinstance(scalar, (int, float, complex, np.number)):
        raise TypeError("Scalar must be real or complex.")

    if not np.isfinite(scalar):
        raise ValueError("Scalar must be finite.")

    return scalar * A


def matrix_transpose(A):
    """
    Return the transpose of a matrix.

    Mathematical definition:
        (A^T)_ij = A_ji

    The transpose does not conjugate complex elements.
    """

    A = validate_matrix(A, name="Matrix A")

    return A.T


def matrix_conjugate_transpose(A):
    """
    Return the conjugate transpose (Hermitian adjoint).

    Mathematical definition:
        A^dagger = (A*)^T

    This operation is particularly important in quantum mechanics.
    """

    A = validate_matrix(A, name="Matrix A")

    return A.conj().T


def matrix_trace(A):
    """
    Calculate the trace of a square matrix.

    Mathematical definition:
        Tr(A) = sum_i A_ii
    """

    A = validate_matrix(A, name="Matrix A", square=True)

    return np.trace(A)


def matrix_determinant(A):
    """
    Calculate the determinant of a square matrix.

    Note
    ----
    For large matrices, determinants may overflow or underflow.
    For numerical diagnostics, slogdet is often preferable.
    """

    A = validate_matrix(A, name="Matrix A", square=True)

    return np.linalg.det(A)


def matrix_slogdet(A):
    """
    Calculate the sign/phase and logarithm of the determinant.

    Returns
    -------
    sign_or_phase : scalar
        Sign for real matrices or complex phase for complex matrices.

    log_absolute_determinant : float
        Natural logarithm of the absolute determinant.

    Mathematical relationship:
        det(A) = sign_or_phase * exp(log_absolute_determinant)
    """

    A = validate_matrix(A, name="Matrix A", square=True)

    return np.linalg.slogdet(A)


def matrix_inverse(A):
    """
    Calculate the inverse of a square matrix.

    Mathematical definition:
        A A^(-1) = I

    Raises
    ------
    ValueError
        If the matrix is singular.

    Important numerical note
    ------------------------
    A matrix can be invertible but ill-conditioned.
    Invertibility and numerical reliability are different concepts.
    """

    A = validate_matrix(A, name="Matrix A", square=True)

    try:
        # NumPy uses numerical factorization to calculate the inverse.
        return np.linalg.inv(A)

    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Matrix is singular; inverse does not exist."
        ) from error


def matrix_norm(A, ord=None):
    """
    Calculate a matrix norm.

    Parameters
    ----------
    A : array-like
        Input matrix.

    ord : optional
        Norm order accepted by numpy.linalg.norm.

        Common examples:
            None : Frobenius norm
            1    : maximum absolute column sum
            inf  : maximum absolute row sum
            2    : spectral norm

    Returns
    -------
    float
        Matrix norm.
    """

    A = validate_matrix(A, name="Matrix A")

    return np.linalg.norm(A, ord=ord)


def identity_matrix(size, dtype=float):
    """
    Construct an identity matrix of the requested size.

    Mathematical property:
        I A = A I = A

    Parameters
    ----------
    size : int
        Number of rows and columns.

    dtype : data type
        Numerical data type of the identity matrix.
    """

    if not isinstance(size, (int, np.integer)):
        raise TypeError("Matrix size must be an integer.")

    if size <= 0:
        raise ValueError("Matrix size must be positive.")

    return np.eye(size, dtype=dtype)


def zero_matrix(rows, columns, dtype=float):
    """
    Construct a zero matrix with the requested dimensions.

    Mathematical property:
        A + 0 = A
    """

    if not isinstance(rows, (int, np.integer)):
        raise TypeError("Number of rows must be an integer.")

    if not isinstance(columns, (int, np.integer)):
        raise TypeError("Number of columns must be an integer.")

    if rows <= 0 or columns <= 0:
        raise ValueError("Matrix dimensions must be positive.")

    return np.zeros((rows, columns), dtype=dtype)
