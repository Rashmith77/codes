
"""
Numerically reliable synthetic division.

This module divides a polynomial P(x) by a linear factor (x - r)
using the synthetic division recurrence, which is a form of
Horner's method.

For coefficients supplied in descending order,

    P(x) = a[0]x^n + a[1]x^(n-1) + ... + a[n]

the recurrence is

    b[0] = a[0]
    b[i] = a[i] + r*b[i-1]

The final recurrence value is the remainder P(r).

Numerical classification uses absolute and relative tolerances.
All calculations are performed using finite floating-point values.

Limitations
-----------
This implementation uses Python floating-point arithmetic.
It is not exact arithmetic and may lose precision for ill-conditioned
polynomials or extreme coefficient scales.

For exact rational polynomial division, use Fraction arithmetic.
"""

import math


def _to_finite_float(value, name):
    """
    Validate a real numeric input and convert it to a finite float.

    Parameters
    ----------
    value : int or float
        Input value to validate.
    name : str
        Name used in error messages.

    Returns
    -------
    float
        Finite floating-point representation.

    Raises
    ------
    TypeError
        If the input is not an integer or float, or is a boolean.
    ValueError
        If the input is non-finite or cannot be represented as a float.
    """

    # Booleans are subclasses of integers in Python, but are not
    # meaningful polynomial coefficients or numerical tolerances.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")

    try:
        converted = float(value)
    except (OverflowError, ValueError):
        raise ValueError(
            f"{name} cannot be represented as a finite float."
        ) from None

    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite.")

    return converted


def synthetic_division(coefficients, root, atol=1e-12, rtol=1e-12):
    """
    Divide a polynomial by (x - root) using synthetic division.

    Parameters
    ----------
    coefficients : list or tuple
        Polynomial coefficients in descending order of powers.
    root : int or float
        Candidate root used in the divisor (x - root).
    atol : float, optional
        Absolute tolerance for numerical root classification.
        Default is 1e-12.
    rtol : float, optional
        Relative tolerance for numerical root classification.
        Default is 1e-12.

    Returns
    -------
    dict
        Dictionary containing:
        - quotient_coefficients: coefficients of the quotient.
        - remainder: signed polynomial remainder.
        - absolute_remainder: magnitude of the remainder.
        - evaluation_scale: scale estimate for P(root).
        - normalized_remainder: scale-normalized remainder.
        - tolerance_threshold: threshold used for classification.
        - is_root: whether the remainder is within the threshold.

    Raises
    ------
    TypeError
        If containers or numerical inputs have invalid types.
    ValueError
        If the polynomial, root, or tolerances are invalid.
    OverflowError
        If an intermediate numerical calculation overflows.

    Notes
    -----
    The polynomial remainder theorem gives

        P(x) = (x - root)Q(x) + P(root).

    Therefore, the remainder is zero in exact arithmetic if and
    only if root is an exact root of the polynomial.

    Floating-point arithmetic requires a tolerance-based decision.
    """

    # ---------------------------------------------------------
    # 1. Validate the polynomial coefficient container.
    # ---------------------------------------------------------

    if not isinstance(coefficients, (list, tuple)):
        raise TypeError("Coefficients must be a list or tuple.")

    if len(coefficients) < 2:
        raise ValueError("Polynomial must have degree at least 1.")

    # Convert every coefficient to a finite float.
    # This also prevents unsupported huge-integer arithmetic later.
    numerical_coefficients = [
        _to_finite_float(c, "Coefficient")
        for c in coefficients
    ]

    # The leading coefficient determines the polynomial degree.
    if numerical_coefficients[0] == 0.0:
        raise ValueError("Leading coefficient cannot be zero.")

    # ---------------------------------------------------------
    # 2. Validate the candidate root and tolerances.
    # ---------------------------------------------------------

    root = _to_finite_float(root, "Root")
    atol = _to_finite_float(atol, "Absolute tolerance")
    rtol = _to_finite_float(rtol, "Relative tolerance")

    if atol < 0.0:
        raise ValueError("Absolute tolerance must be non-negative.")

    if rtol < 0.0:
        raise ValueError("Relative tolerance must be non-negative.")

    # ---------------------------------------------------------
    # 3. Initialize synthetic division.
    # ---------------------------------------------------------

    # The first quotient coefficient is the leading coefficient.
    quotient = [numerical_coefficients[0]]

    # Initialize the evaluation scale with |a[0]|.
    # This scale tracks the magnitude of the Horner evaluation.
    scale = abs(numerical_coefficients[0])

    # ---------------------------------------------------------
    # 4. Apply the Horner synthetic division recurrence.
    # ---------------------------------------------------------

    for coefficient in numerical_coefficients[1:]:

        # b[i] = a[i] + root*b[i-1]
        #
        # This recurrence calculates the next quotient
        # coefficient without explicitly evaluating powers.
        next_value = quotient[-1] * root + coefficient

        # S[i] = |root|*S[i-1] + |a[i]|
        #
        # This estimates the absolute scale of the polynomial
        # evaluation and supports scale-aware root classification.
        next_scale = scale * abs(root) + abs(coefficient)

        # Floating-point overflow can produce infinity.
        # Reject non-finite intermediate results immediately.
        if not math.isfinite(next_value) or not math.isfinite(next_scale):
            raise OverflowError(
                "Numerical overflow during synthetic division."
            )

        quotient.append(next_value)
        scale = next_scale

    # ---------------------------------------------------------
    # 5. Extract the polynomial remainder.
    # ---------------------------------------------------------

    # The final synthetic division value equals P(root).
    remainder = quotient.pop()

    absolute_remainder = abs(remainder)

    # Floating-point underflow can reduce the evaluation scale to zero.
    # Handle this case without performing an invalid division.
    if scale == 0.0:
        normalized_remainder = (
            0.0 if absolute_remainder == 0.0 else float("inf")
        )
    else:
        normalized_remainder = absolute_remainder / scale

    # ---------------------------------------------------------
    # 6. Calculate the numerical root-classification threshold.
    # ---------------------------------------------------------

    # A candidate is accepted when
    #
    # |P(root)| <= atol + rtol*S
    #
    # where S is the evaluation scale.
    relative_threshold = rtol * scale

    threshold = atol + relative_threshold

    # Check the threshold separately because its multiplication
    # and addition can overflow even when their inputs are finite.
    if not math.isfinite(relative_threshold) or not math.isfinite(threshold):
        raise OverflowError(
            "Numerical overflow while calculating tolerance threshold."
        )

    is_root = absolute_remainder <= threshold

    # ---------------------------------------------------------
    # 7. Return the complete numerical diagnostics.
    # ---------------------------------------------------------

    return {
        "quotient_coefficients": quotient,
        "remainder": remainder,
        "absolute_remainder": absolute_remainder,
        "evaluation_scale": scale,
        "normalized_remainder": normalized_remainder,
        "tolerance_threshold": threshold,
        "is_root": is_root
    }
