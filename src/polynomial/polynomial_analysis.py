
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

import math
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


def _multiply_polynomials(first, second):
    """
    Multiply two polynomials using exact rational arithmetic.

    Coefficients are stored in descending order.
    """

    result = [
        Fraction(0)
        for _ in range(len(first) + len(second) - 1)
    ]

    for i, first_coefficient in enumerate(first):
        for j, second_coefficient in enumerate(second):
            result[i + j] += (
                Fraction(first_coefficient)
                * Fraction(second_coefficient)
            )

    return result


def _reconstruct_polynomial(rational_roots, remaining):
    """
    Reconstruct a polynomial from its extracted rational factors
    and its remaining polynomial.

    Returns exact coefficients and an exact verification result.
    """

    reconstructed = [Fraction(1)]

    linear_factors = []

    for item in rational_roots:
        root = Fraction(item["value"])
        multiplicity = item["multiplicity"]

        linear_factors.append({
            "root": root,
            "multiplicity": multiplicity,
        })

        linear_factor = [
            Fraction(1),
            -root,
        ]

        for _ in range(multiplicity):
            reconstructed = _multiply_polynomials(
                reconstructed,
                linear_factor,
            )

    reconstructed = _multiply_polynomials(
        reconstructed,
        remaining,
    )

    return {
        "factorization": {
            "linear_factors": linear_factors,
            "remaining_factor": [
                Fraction(value) for value in remaining
            ],
        },
        "reconstruction": {
            "reconstructed_coefficients": reconstructed,
        },
    }



def _calculate_normalized_residual(coefficients, x, absolute_residual):
    """
    Calculate a scale-aware polynomial residual.

    The denominator is evaluated using scaled logarithmic terms
    to avoid overflow from direct powers and summation.
    """

    if absolute_residual == 0.0:
        return 0.0

    absolute_x = abs(x)

    if absolute_x == 0.0:
        denominator = abs(float(coefficients[-1]))
        if denominator == 0.0:
            raise ArithmeticError("Cannot normalize a nonzero residual.")
        return absolute_residual / denominator

    log_terms = []

    for index, coefficient in enumerate(coefficients):
        coefficient = abs(coefficient)

        if coefficient == 0:
            continue

        power = len(coefficients) - index - 1

        log_terms.append(
            math.log(coefficient) + power * math.log(absolute_x)
        )

    if not log_terms:
        raise ArithmeticError("Cannot normalize a nonzero residual.")

    maximum = max(log_terms)

    scaled_sum = math.fsum(
        math.exp(term - maximum)
        for term in log_terms
    )

    log_denominator = maximum + math.log(scaled_sum)
    log_residual = math.log(absolute_residual)
    log_ratio = log_residual - log_denominator

    if log_ratio >= 0:
        return 1.0

    return math.exp(log_ratio)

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

        absolute_residual = abs(residual)

        normalized_residual = _calculate_normalized_residual(
            normalized,
            float(root),
            absolute_residual,
        )

        verification.append({
            "root": root,
            "multiplicity": item["multiplicity"],
            "absolute_residual": absolute_residual,
            "normalized_residual": normalized_residual,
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

    # 8. Reconstruct the original polynomial exactly.
    reconstruction_result = _reconstruct_polynomial(
        structured_roots,
        remaining,
    )

    reconstructed_coefficients = (
        reconstruction_result["reconstruction"][
            "reconstructed_coefficients"
        ]
    )

    reconstruction_verified = (
        reconstructed_coefficients
        == [Fraction(value) for value in normalized]
    )

    reconstruction_result["reconstruction"]["verified"] = (
        reconstruction_verified
    )

    # 9. Calculate root classification and multiplicity summaries.
    distinct_root_count = len(structured_roots)

    total_root_multiplicity = sum(
        item["multiplicity"] for item in structured_roots
    )

    has_repeated_roots = any(
        item["multiplicity"] > 1 for item in structured_roots
    )

    has_unresolved_factor = remaining_degree > 0

    # Confirm that the extracted roots and remaining factor
    # account for the complete polynomial degree.
    if total_root_multiplicity + remaining_degree != degree:
        raise ArithmeticError(
            "Root multiplicities and remaining degree do not "
            "match the original polynomial degree."
        )

    # 10. Return the standardized analysis result.
    return {
        "coefficients": normalized,
        "degree": degree,
        "rational_roots": structured_roots,
        "verification": verification,
        "remaining_polynomial_coefficients": remaining,
        "remaining_degree": remaining_degree,
        "complete": rational_result["complete"],
        "classification": classification,
        "distinct_rational_root_count": distinct_root_count,
        "total_rational_root_multiplicity": total_root_multiplicity,
        "has_repeated_rational_roots": has_repeated_roots,
        "has_unresolved_factor": has_unresolved_factor,
        **reconstruction_result,
    }
