"""
Numerically stable norm utilities for linear-system algorithms.

The functions in this module use scaling to reduce intermediate
overflow and underflow during norm calculations.
"""

import numpy as np


def stable_vector_norm(vector):
    """
    Calculate the Euclidean norm of a finite one-dimensional vector.

    Scaling by the largest absolute component prevents intermediate
    squaring from overflowing or underflowing unnecessarily.

    Parameters
    ----------
    vector : array-like
        Real or complex one-dimensional vector.

    Returns
    -------
    float
        Euclidean norm. The result may be infinity only if the
        mathematical norm exceeds the floating-point range.
    """

    vector = np.asarray(vector)

    if vector.ndim != 1:
        raise ValueError("Input must be a one-dimensional vector.")

    if vector.dtype.kind not in "iufc":
        raise ValueError("Input must contain numeric values.")

    if not np.all(np.isfinite(vector)):
        raise ValueError("Input must contain finite values.")

    if vector.size == 0:
        return 0.0

    # Find the largest component magnitude.
    scale = float(np.max(np.abs(vector)))

    # The zero vector has zero Euclidean norm.
    if scale == 0.0:
        return 0.0

    # Normalize before squaring to avoid unnecessary overflow.
    normalized = vector / scale

    normalized_norm = np.sqrt(
        np.sum(np.abs(normalized) ** 2, dtype=np.float64)
    )

    # Multiplication can still overflow if the true norm is
    # outside the representable floating-point range.
    with np.errstate(over="ignore"):
        result = scale * normalized_norm

    return float(result)


def stable_matrix_spectral_norm(matrix):
    """
    Calculate the spectral norm of a finite two-dimensional matrix.

    The matrix is scaled before its singular values are calculated.

    Parameters
    ----------
    matrix : array-like
        Real or complex two-dimensional matrix.

    Returns
    -------
    float
        Spectral norm, equal to the largest singular value.
    """

    matrix = np.asarray(matrix)

    if matrix.ndim != 2:
        raise ValueError("Input must be a two-dimensional matrix.")

    if matrix.dtype.kind not in "iufc":
        raise ValueError("Input must contain numeric values.")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Input must contain finite values.")

    if matrix.size == 0:
        return 0.0

    # Scaling improves the dynamic range presented to the SVD.
    scale = float(np.max(np.abs(matrix)))

    if scale == 0.0:
        return 0.0

    normalized = matrix / scale

    normalized_norm = float(
        np.linalg.norm(normalized, ord=2)
    )

    with np.errstate(over="ignore"):
        result = scale * normalized_norm

    return float(result)
