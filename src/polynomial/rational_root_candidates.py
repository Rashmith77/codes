
"""
Rational Root Theorem candidate generation.

This module generates possible rational roots of a polynomial
with integer coefficients.

For

    P(x) = a[0]x^n + ... + a[n-1]x + a[n],

the Rational Root Theorem states that any rational root p/q
in lowest terms must satisfy:

    p divides a[n]
    q divides a[0]

The module generates all such candidates but does not determine
whether they are actual polynomial roots.

Mathematical calculations use Python integers and fractions,
avoiding floating-point approximation.

Limitations
-----------
Divisor generation uses trial division up to the square root
of the input integer. Very large coefficients can therefore
require substantial computation.
"""

from fractions import Fraction
from math import isqrt


def positive_divisors(number):
    """
    Generate all positive divisors of a nonzero integer.

    Parameters
    ----------
    number : int
        Nonzero integer whose positive divisors are required.

    Returns
    -------
    list of int
        Unique positive divisors in ascending order.

    Raises
    ------
    TypeError
        If number is not an integer or is a Boolean.
    ValueError
        If number is zero.

    Notes
    -----
    If d divides N, then N/d is also a divisor.

    Therefore, it is sufficient to search up to sqrt(|N|).
    Integer square root avoids floating-point rounding errors.
    """

    # Reject Boolean values explicitly because bool is a subclass
    # of int in Python.
    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError("Input must be an integer.")

    # Positive divisors are unchanged when the sign is removed.
    number = abs(number)

    # Every positive integer divides zero, so zero has infinitely
    # many positive divisors.
    if number == 0:
        raise ValueError("Zero has infinitely many divisors.")

    divisors = set()

    # Search only up to the integer square root.
    # Each divisor found has a corresponding paired divisor.
    for value in range(1, isqrt(number) + 1):

        if number % value == 0:

            # Add the divisor itself.
            divisors.add(value)

            # Add its paired divisor.
            # Avoid duplicate insertion when number is a perfect square.
            divisors.add(number // value)

    # Sorting produces a deterministic ascending result.
    return sorted(divisors)


def rational_root_candidates(coefficients):
    """
    Generate possible rational roots using the Rational Root Theorem.

    Parameters
    ----------
    coefficients : list or tuple
        Integer polynomial coefficients in descending order of powers.

    Returns
    -------
    list of Fraction
        Unique rational root candidates in ascending order.

    Raises
    ------
    TypeError
        If the coefficient container or any coefficient has an
        unsupported type.
    ValueError
        If the polynomial has invalid degree, a zero leading
        coefficient, or a zero constant coefficient.

    Notes
    -----
    If the constant coefficient is zero, zero is already a root.
    Factor out x before generating candidates for the remaining
    polynomial.

    Generated candidates are possibilities, not verified roots.
    """

    # ---------------------------------------------------------
    # 1. Validate the coefficient container.
    # ---------------------------------------------------------

    if not isinstance(coefficients, (list, tuple)):
        raise TypeError("Coefficients must be a list or tuple.")

    if len(coefficients) < 2:
        raise ValueError("Polynomial degree must be at least 1.")

    # ---------------------------------------------------------
    # 2. Validate integer coefficients.
    # ---------------------------------------------------------

    for coefficient in coefficients:

        # Reject Boolean values even though bool inherits from int.
        if isinstance(coefficient, bool) or not isinstance(coefficient, int):
            raise TypeError("All coefficients must be integers.")

    # ---------------------------------------------------------
    # 3. Extract leading and constant coefficients.
    # ---------------------------------------------------------

    leading = coefficients[0]
    constant = coefficients[-1]

    if leading == 0:
        raise ValueError("Leading coefficient cannot be zero.")

    # A zero constant coefficient means P(0) = 0.
    # The caller should extract this known root first.
    if constant == 0:
        raise ValueError(
            "Zero is a root. Factor out x before generating "
            "the remaining candidates."
        )

    # ---------------------------------------------------------
    # 4. Generate numerator and denominator divisors.
    # ---------------------------------------------------------

    # For a possible rational root p/q:
    # p divides the constant coefficient.
    # q divides the leading coefficient.
    numerator_divisors = positive_divisors(constant)
    denominator_divisors = positive_divisors(leading)

    # ---------------------------------------------------------
    # 5. Construct unique positive and negative candidates.
    # ---------------------------------------------------------

    candidates = set()

    for p in numerator_divisors:

        for q in denominator_divisors:

            # Fraction automatically reduces p/q to lowest terms.
            candidates.add(Fraction(p, q))

            # A rational root can also be negative.
            candidates.add(Fraction(-p, q))

    # ---------------------------------------------------------
    # 6. Return candidates in deterministic ascending order.
    # ---------------------------------------------------------

    return sorted(candidates)
