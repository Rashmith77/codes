"""Shared validation for linear transformations and basis changes."""

import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance


def validate_change_of_basis(matrix, tolerance=None):
    """
    Validate an invertible square change-of-basis matrix.

    The relative singular-value threshold determines numerical
    invertibility. A matrix may be mathematically invertible but
    too ill-conditioned for a reliable numerical basis change.
    """
    P = validate_matrix(matrix, name="Change-of-basis matrix", square=True)

    singular_values = np.linalg.svd(P, compute_uv=False)
    largest = float(singular_values[0])

    default_tolerance = (
        np.finfo(float).eps * P.shape[0] * 100
    )
    tolerance = validate_tolerance(tolerance, default_tolerance)

    if largest == 0.0:
        raise ValueError("Change-of-basis matrix must be invertible.")

    relative_smallest = float(singular_values[-1] / largest)

    if relative_smallest <= tolerance:
        raise ValueError(
            "Change-of-basis matrix is singular or numerically "
            "ill-conditioned at the selected tolerance."
        )

    condition_number = float(largest / singular_values[-1])

    return {
        "matrix": P,
        "tolerance": tolerance,
        "singular_values": singular_values,
        "relative_smallest_singular_value": relative_smallest,
        "condition_number": condition_number,
    }


def validate_vector(vector, dimension=None, name="Vector"):
    """Validate a finite one-dimensional real or complex vector."""
    try:
        result = np.asarray(vector)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a numerical vector.") from error

    if result.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if result.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain numerical values.")

    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values.")

    if dimension is not None and result.size != dimension:
        raise ValueError(
            f"{name} must have length {dimension}; got {result.size}."
        )

    if result.dtype.kind in "iu":
        result = result.astype(np.float64)

    return result
