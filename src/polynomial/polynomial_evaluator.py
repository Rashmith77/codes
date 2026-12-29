"""
Module: polynomial_evaluator.py

Project:
    Mathematical Computing Laboratory

Purpose:
    Evaluate arbitrary-degree polynomials using
    generalized Horner's method.

Polynomial representation:
    P(x) = a_n*x^n + ... + a_1*x + a_0

Coefficient convention:
    Coefficients must be supplied in descending order.

Numerical method:
    Generalized Horner recurrence, using fused
    multiply-add where available.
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
        If conversion or numerical evaluation overflows.
    """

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

    validated_coefficients = []

    for index, coefficient in enumerate(values):

        if isinstance(coefficient, bool) or not isinstance(
            coefficient, Real
        ):
            raise TypeError(
                f"Coefficient at index {index} must be real."
            )

        try:
            value = float(coefficient)
        except OverflowError as exc:
            raise OverflowError(
                f"Coefficient at index {index} is too large "
                "for floating-point evaluation."
            ) from exc

        if not math.isfinite(value):
            raise ValueError(
                f"Coefficient at index {index} must be finite."
            )

        validated_coefficients.append(value)

    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError("Evaluation point x must be real.")

    try:
        x_value = float(x)
    except OverflowError as exc:
        raise OverflowError(
            "Evaluation point x is too large for floating-point evaluation."
        ) from exc

    if not math.isfinite(x_value):
        raise ValueError("Evaluation point x must be finite.")

    result = validated_coefficients[0]

    fma = getattr(math, "fma", None)

    for coefficient in validated_coefficients[1:]:

        if fma is not None:
            result = fma(result, x_value, coefficient)
        else:
            result = result * x_value + coefficient

        if not math.isfinite(result):
            raise OverflowError(
                "Polynomial evaluation produced a non-finite result."
            )

    return result
