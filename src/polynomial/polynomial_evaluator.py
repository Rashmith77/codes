
"""
Module: polynomial_evaluator.py

Project:
    Mathematical Computing Laboratory

Purpose:
    Evaluate arbitrary-degree polynomials using
    the generalized Horner's method.

Polynomial representation:
    P(x) = a_n*x^n + ... + a_1*x + a_0

Coefficient convention:
    Coefficients must be supplied in descending
    order of powers.

    Example:
        2*x^3 - 3*x^2 + 4*x - 5

        coefficients = [2, -3, 4, -5]

Numerical method:
    Generalized Horner's recurrence.

    b_n = a_n

    b_k = a_k + x*b_(k+1)

    P(x) = b_0
"""

import math
from numbers import Real
from typing import Sequence


def evaluate_polynomial(
    coefficients: Sequence[Real],
    x: Real,
) -> float:
    """
    Evaluate a polynomial using generalized Horner's method.

    Parameters
    ----------
    coefficients : Sequence[Real]
        Polynomial coefficients in descending order.

    x : Real
        Point at which the polynomial is evaluated.

    Returns
    -------
    float
        Evaluated polynomial value.

    Raises
    ------
    TypeError
        If inputs are not real numerical values.
    ValueError
        If inputs are empty or non-finite.
    OverflowError
        If numerical evaluation overflows.
    """

    # Validate the coefficient container.
    if isinstance(coefficients, (str, bytes)):
        raise TypeError("Coefficients must be a numerical sequence.")

    try:
        values = list(coefficients)
    except TypeError as exc:
        raise TypeError(
            "Coefficients must be an iterable sequence."
        ) from exc

    if not values:
        raise ValueError("Coefficient sequence cannot be empty.")

    # Validate and convert coefficients.
    validated_coefficients = []

    for index, coefficient in enumerate(values):

        if isinstance(coefficient, bool) or not isinstance(
            coefficient, Real
        ):
            raise TypeError(
                f"Coefficient at index {index} must be real."
            )

        value = float(coefficient)

        if not math.isfinite(value):
            raise ValueError(
                f"Coefficient at index {index} must be finite."
            )

        validated_coefficients.append(value)

    # Validate evaluation point.
    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError("Evaluation point x must be real.")

    x_value = float(x)

    if not math.isfinite(x_value):
        raise ValueError("Evaluation point x must be finite.")

    # Generalized Horner recurrence.
    result = validated_coefficients[0]

    for coefficient in validated_coefficients[1:]:

        result = result * x_value + coefficient

        if not math.isfinite(result):
            raise OverflowError(
                "Polynomial evaluation produced a non-finite result."
            )

    return result
