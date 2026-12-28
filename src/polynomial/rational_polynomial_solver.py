
"""
Exact rational polynomial root solver.

This module discovers rational roots of integer-coefficient
polynomials using three mathematical techniques:

1. Rational Root Theorem:
   Generates possible rational roots.

2. Exact synthetic division:
   Verifies candidates and reduces polynomial degree.

3. Fraction arithmetic:
   Maintains exact rational values without floating-point error.

For a polynomial

    P(x) = a[0]x^n + ... + a[n-1]x + a[n],

the algorithm repeatedly extracts rational linear factors.

Repeated roots are retained with their algebraic multiplicities.

Limitations
-----------
The algorithm discovers rational roots only.

If the remaining polynomial has irrational or complex roots,
those factors remain in the returned polynomial.

The Rational Root Theorem uses divisor enumeration, which can
be computationally expensive for very large integer coefficients.
"""

from fractions import Fraction
from functools import reduce
from math import gcd, lcm

from src.polynomial.rational_root_candidates import (
    rational_root_candidates,
)


def _normalize_integer_coefficients(coefficients):
    """
    Convert rational polynomial coefficients into primitive integers.

    Parameters
    ----------
    coefficients : list of Fraction
        Polynomial coefficients in descending powers.

    Returns
    -------
    list of int
        Equivalent integer coefficients with:
        - No common integer factor greater than one.
        - A positive leading coefficient.

    Notes
    -----
    Multiplying a polynomial by a nonzero constant does not
    change its roots.

    First, multiply by the least common multiple of all
    denominators to eliminate fractions.

    Then divide by the greatest common divisor of the integer
    coefficients to obtain primitive integer coefficients.
    """

    # Extract denominators from all rational coefficients.
    denominators = [
        value.denominator
        for value in coefficients
    ]

    # Find the smallest positive integer divisible by every denominator.
    # Multiplying by this value converts every coefficient into an integer.
    common_denominator = lcm(*denominators)

    # Eliminate denominators while preserving the polynomial's roots.
    integers = [
        value.numerator * (common_denominator // value.denominator)
        for value in coefficients
    ]

    # Find the greatest common divisor of all coefficient magnitudes.
    # Dividing by it produces primitive integer coefficients.
    common_factor = reduce(
        gcd,
        (abs(value) for value in integers)
    )

    # Remove the common factor when one exists.
    if common_factor:
        integers = [
            value // common_factor
            for value in integers
        ]

    # Adopt a positive leading coefficient for consistent normalization.
    if integers[0] < 0:
        integers = [
            -value
            for value in integers
        ]

    return integers


def _exact_synthetic_division(coefficients, root):
    """
    Divide a polynomial by (x - root) using exact arithmetic.

    Parameters
    ----------
    coefficients : list of Fraction
        Polynomial coefficients in descending powers.
    root : Fraction
        Candidate rational root.

    Returns
    -------
    tuple
        (quotient_coefficients, remainder)

    Notes
    -----
    The synthetic division recurrence is

        b[0] = a[0]

        b[i] = a[i] + root*b[i-1]

    The final recurrence value is exactly P(root).

    Fraction arithmetic ensures that no floating-point tolerance
    is required to determine whether the remainder is zero.
    """

    # Initialize the quotient with the leading coefficient.
    quotient = [
        Fraction(coefficients[0])
    ]

    # Apply the exact synthetic division recurrence.
    for coefficient in coefficients[1:]:

        # Calculate the next quotient coefficient.
        next_coefficient = (
            quotient[-1] * root + coefficient
        )

        quotient.append(next_coefficient)

    # The final element is the exact polynomial remainder.
    remainder = quotient.pop()

    return quotient, remainder


def solve_rational_polynomial(coefficients):
    """
    Discover rational roots of an integer-coefficient polynomial.

    Parameters
    ----------
    coefficients : list or tuple
        Integer coefficients in descending order of powers.

    Returns
    -------
    dict
        Dictionary containing:

        rational_roots:
            List of discovered Fraction roots, including multiplicity.

        remaining_polynomial_coefficients:
            Exact Fraction coefficients of the unresolved polynomial.

        remaining_degree:
            Degree of the remaining polynomial.

        complete:
            True if all polynomial factors have been extracted
            as rational linear factors, leaving a constant.

    Raises
    ------
    TypeError
        If the coefficient container or its elements have invalid types.
    ValueError
        If the polynomial has degree less than one or a zero
        leading coefficient.

    Notes
    -----
    A zero constant coefficient means zero is a root.

    The algorithm extracts zero roots before applying the
    Rational Root Theorem to the remaining polynomial.

    A remaining polynomial of degree greater than zero may
    contain irrational or complex roots.
    """

    # ---------------------------------------------------------
    # 1. Validate the input polynomial.
    # ---------------------------------------------------------

    if not isinstance(coefficients, (list, tuple)):
        raise TypeError(
            "Coefficients must be a list or tuple."
        )

    if len(coefficients) < 2:
        raise ValueError(
            "Polynomial degree must be at least 1."
        )

    # Accept only genuine integers.
    # Boolean values are rejected explicitly because bool is
    # a subclass of int in Python.
    for coefficient in coefficients:

        if (
            isinstance(coefficient, bool)
            or not isinstance(coefficient, int)
        ):
            raise TypeError(
                "All coefficients must be integers."
            )

    # A zero leading coefficient means the supplied polynomial
    # has a lower degree than the coefficient list indicates.
    if coefficients[0] == 0:
        raise ValueError(
            "Leading coefficient cannot be zero."
        )

    # ---------------------------------------------------------
    # 2. Convert coefficients into exact rational numbers.
    # ---------------------------------------------------------

    # Fraction preserves exact integer and rational arithmetic.
    remaining = [
        Fraction(value)
        for value in coefficients
    ]

    # This list stores every discovered rational root.
    # Repeated entries represent repeated algebraic roots.
    roots = []

    # ---------------------------------------------------------
    # 3. Directly solve a linear polynomial.
    # ---------------------------------------------------------

    # For ax + b = 0, the exact solution is -b/a.
    # This avoids unnecessary divisor enumeration and works
    # even when a and b are extremely large integers.
    if len(remaining) == 2:
        root = -remaining[1] / remaining[0]
        roots.append(root)
        remaining = [remaining[0]]

    # ---------------------------------------------------------
    # 4. Repeatedly extract rational linear factors.
    # ---------------------------------------------------------

    while len(remaining) > 1:

        # -----------------------------------------------------
        # 3A. Check whether zero is a root.
        # -----------------------------------------------------

        # By the Factor Theorem:
        #
        # P(0) = 0  <=>  x divides P(x).
        #
        # Remove the constant coefficient to divide by x.
        # Repeating this operation preserves multiplicity.
        if remaining[-1] == 0:

            roots.append(Fraction(0))

            remaining.pop()

            continue

        # -----------------------------------------------------
        # 3B. Normalize the current polynomial.
        # -----------------------------------------------------

        # The Rational Root Theorem requires integer coefficients.
        # Convert the current rational coefficients into primitive
        # integer coefficients without changing their roots.
        integer_coefficients = (
            _normalize_integer_coefficients(remaining)
        )

        # -----------------------------------------------------
        # 3C. Generate possible rational roots.
        # -----------------------------------------------------

        candidates = rational_root_candidates(
            integer_coefficients
        )

        # This flag records whether a candidate successfully
        # reduced the current polynomial.
        found_root = False

        # -----------------------------------------------------
        # 3D. Verify candidates using exact synthetic division.
        # -----------------------------------------------------

        for candidate in candidates:

            quotient, remainder = _exact_synthetic_division(
                remaining,
                candidate
            )

            # An exact zero remainder proves that the candidate
            # is a genuine rational root.
            if remainder == 0:

                # Record the discovered root.
                roots.append(candidate)

                # Replace the current polynomial with its quotient.
                # This reduces its degree by exactly one.
                remaining = quotient

                found_root = True

                # Restart the outer loop using the reduced polynomial.
                # This also allows repeated roots to be discovered.
                break

        # -----------------------------------------------------
        # 3E. Stop if no rational root exists among the candidates.
        # -----------------------------------------------------

        if not found_root:
            break

    # ---------------------------------------------------------
    # 4. Construct the final result.
    # ---------------------------------------------------------

    remaining_degree = len(remaining) - 1

    # A constant remaining polynomial means every nonconstant
    # factor has been extracted as a rational linear factor.
    complete = remaining_degree == 0

    return {
        "rational_roots": roots,
        "remaining_polynomial_coefficients": remaining,
        "remaining_degree": remaining_degree,
        "complete": complete,
    }
