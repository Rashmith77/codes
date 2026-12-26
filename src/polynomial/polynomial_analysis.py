
"""
Polynomial analysis engine.

Combines exact rational-root extraction with numerical residual
verification.

Coefficients are supplied in descending order.

Scope:
- Integer-coefficient polynomials.
- Exact rational-root extraction.
- Algebraic multiplicities.
- Remaining polynomial factor.
- Numerical residual verification.
"""

from collections import Counter
from fractions import Fraction
from numbers import Integral

from src.polynomial.polynomial_evaluator import evaluate_polynomial
from src.polynomial.rational_polynomial_solver import (
    solve_rational_polynomial,
)


def _validate_coefficients(coefficients):
    """
    Validate integer polynomial coefficients.

    Parameters
    ----------
    coefficients : list or tuple
        Integer coefficients in descending order.

    Returns
    -------
    list[int]
        Validated coefficients.
    """

    if not isinstance(coefficients, (list, tuple)):
        raise TypeError("Coefficients must be a list or tuple.")

    if not coefficients:
        raise ValueError("At least one coefficient is required.")

    normalized = []

    for coefficient in coefficients:
        if isinstance(coefficient, bool) or not isinstance(
            coefficient, Integral
        ):
            raise TypeError("All coefficients must be integers.")

        normalized.append(int(coefficient))

    if len(normalized) < 2:
        raise ValueError("A non-constant polynomial is required.")

    if normalized[0] == 0:
        raise ValueError("The leading coefficient cannot be zero.")

    return normalized


def _classify_rational_roots(roots):
    """
    Describe the distinct rational roots discovered.

    Multiplicity does not increase the distinct-root count.
    """

    if not roots:
        return "no rational roots found"

    count = len(roots)

    if count == 1:
        return "one distinct rational root"

    return f"{count} distinct rational roots"


def analyze_polynomial(coefficients):
    """
    Perform exact rational-root analysis of an integer polynomial.

    Parameters
    ----------
    coefficients : list or tuple
        Integer coefficients in descending order.

    Returns
    -------
    dict
        Standardized polynomial analysis results.
    """

    # 1. Validate the input.
    normalized = _validate_coefficients(coefficients)

    degree = len(normalized) - 1

    # 2. Discover rational roots using the exact solver.
    rational_result = solve_rational_polynomial(normalized)

    # The solver returns a list.
    # Repeated entries represent algebraic multiplicities.
    rational_roots = rational_result["rational_roots"]

    # 3. Count the occurrences of each exact rational root.
    root_counts = Counter(
        Fraction(root) for root in rational_roots
    )

    # 4. Construct a structured, consistently sorted root list.
    structured_roots = []

    for root, multiplicity in sorted(root_counts.items()):

        structured_roots.append({
            "value": root,
            "multiplicity": multiplicity,
        })

    # 5. Numerically verify each extracted root.
    verification = []

    for item in structured_roots:

        root = item["value"]

        residual = evaluate_polynomial(
            normalized,
            float(root),
        )

        verification.append({
            "root": root,
            "multiplicity": item["multiplicity"],
            "absolute_residual": abs(residual),
        })

    # 6. Preserve the unresolved polynomial exactly.
    remaining = rational_result[
        "remaining_polynomial_coefficients"
    ]

    remaining_degree = rational_result["remaining_degree"]

    # 7. Classify the discovered rational roots.
    classification = _classify_rational_roots(
        structured_roots
    )

    # 8. Return the standardized analysis result.
    return {
        "coefficients": normalized,
        "degree": degree,
        "rational_roots": structured_roots,
        "verification": verification,
        "remaining_polynomial_coefficients": remaining,
        "remaining_degree": remaining_degree,
        "complete": rational_result["complete"],
        "classification": classification,
    }
