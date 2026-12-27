
"""
Shared numerical validation utilities for linear-system algorithms.

This module centralizes tolerance validation so that Gaussian
elimination, Gauss-Jordan elimination and LU decomposition
apply consistent input-validation rules.
"""

import numbers

import numpy as np


def validate_tolerance(tolerance, default_tolerance, name="tolerance"):
    """
    Validate a numerical tolerance and return it as a float.

    Parameters
    ----------
    tolerance : real number or None
        User-supplied tolerance. None selects the default.
    default_tolerance : real number
        Algorithm-specific default tolerance.
    name : str
        Name used in validation error messages.

    Returns
    -------
    float
        Validated non-negative finite tolerance.

    Notes
    -----
    Boolean values are rejected even though Python treats bool
    as a subclass of int. Complex values are also rejected
    because tolerances must be real and non-negative.
    """

    if tolerance is None:
        tolerance = default_tolerance

    # Reject booleans explicitly: True and False are not meaningful
    # numerical tolerance specifications.
    if isinstance(tolerance, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a boolean.")

    # Accept Python and NumPy real scalar types, but reject strings,
    # arrays, complex numbers and other non-real objects.
    if not isinstance(tolerance, numbers.Real):
        raise ValueError(f"{name} must be a real number.")

    tolerance = float(tolerance)

    # NaN and infinity cannot define meaningful pivot thresholds.
    if not np.isfinite(tolerance):
        raise ValueError(f"{name} must be finite.")

    if tolerance < 0:
        raise ValueError(f"{name} cannot be negative.")

    return tolerance
