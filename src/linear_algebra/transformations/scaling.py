"""Uniform and non-uniform linear scaling transformations."""

import numbers
import numpy as np

from src.linear_algebra.transformations.transformation_validation import (
    validate_vector,
)


def _validate_scale(scale):
    if isinstance(scale, (bool, np.bool_)):
        raise ValueError("Scale must not be boolean.")

    if isinstance(scale, numbers.Real):
        values = np.asarray([scale], dtype=float)
    else:
        try:
            values = np.asarray(scale)
        except (TypeError, ValueError) as error:
            raise ValueError("Scale must be real numerical data.") from error

    if values.dtype.kind not in "iuf":
        raise ValueError("Scale values must be real numbers.")

    values = values.astype(float)

    if not np.all(np.isfinite(values)):
        raise ValueError("Scale values must be finite.")

    return values


def scaling_matrix(scale, dimension=None):
    """
    Construct a uniform or axis-dependent scaling matrix.

    A scalar produces uniform scaling. A vector produces
    independent scaling along each coordinate axis.
    """
    values = _validate_scale(scale)

    if values.ndim == 0 or values.size == 1:
        if dimension is None:
            raise ValueError(
                "Dimension is required for uniform scalar scaling."
            )
        if isinstance(dimension, (bool, np.bool_)) or not isinstance(
            dimension, numbers.Integral
        ) or dimension <= 0:
            raise ValueError("Dimension must be a positive integer.")

        return float(values.reshape(-1)[0]) * np.eye(int(dimension))

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Non-uniform scales must be a nonempty vector.")

    if dimension is not None and values.size != dimension:
        raise ValueError("Scale vector length must match dimension.")

    return np.diag(values)


def scale_vector(vector, scale):
    """Actively scale a vector along one or more coordinate axes."""
    v = validate_vector(vector)
    S = scaling_matrix(scale, dimension=v.size)

    return {
        "scaling_matrix": S,
        "original_vector": v,
        "scaled_vector": S @ v,
    }
