"""
Module: quadratic_solver.py

Purpose:
    Solve quadratic equations with improved numerical accuracy.

Equation:
    a*x**2 + b*x + c = 0

Methods:
    - Input validation
    - High-precision discriminant calculation
    - Cancellation-resistant real-root calculation
    - Complex-conjugate root calculation
    - Absolute and normalized residual verification
"""

import math
from decimal import Decimal, localcontext
from numbers import Real


def validate_coefficients(a: Real, b: Real, c: Real):
    """Validate coefficients and convert them to finite floats."""

    values = []

    for index, value in enumerate((a, b, c), start=1):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"Coefficient {index} must be a real number."
            )

        try:
            value = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                f"Coefficient {index} cannot be represented as a float."
            ) from exc

        if not math.isfinite(value):
            raise ValueError(
                f"Coefficient {index} must be finite."
            )

        values.append(value)

    a, b, c = values

    if a == 0.0:
        raise ValueError("Coefficient 'a' cannot be zero.")

    return a, b, c


def _decimal_coefficients(a, b, c):
    """Convert floats to their exact decimal representations."""
    return (
        Decimal.from_float(a),
        Decimal.from_float(b),
        Decimal.from_float(c),
    )


def _calculate_decimal_discriminant(a, b, c):
    """Calculate the discriminant using high-precision arithmetic."""

    with localcontext() as context:
        context.prec = 100

        A, B, C = _decimal_coefficients(a, b, c)

        return B * B - Decimal(4) * A * C


def calculate_discriminant(a: float, b: float, c: float) -> float:
    """
    Calculate the discriminant.

    Returns infinity if its magnitude exceeds the float range.
    """

    a, b, c = validate_coefficients(a, b, c)
    discriminant = _calculate_decimal_discriminant(a, b, c)

    return float(discriminant)


def evaluate_polynomial(a: float, b: float, c: float, x: complex):
    """Evaluate P(x) = ax² + bx + c using Horner's method."""
    return (a * x + b) * x + c


def calculate_residual(a: float, b: float, c: float, root: complex):
    """Calculate the absolute residual |P(root)|."""
    return float(abs(evaluate_polynomial(a, b, c, root)))


def calculate_scaled_residual(
    a: float,
    b: float,
    c: float,
    root: complex,
):
    """
    Calculate the normalized residual:

    |P(x)| / (|a||x|² + |b||x| + |c|)
    """

    x = complex(root)
    magnitude = abs(x)

    denominator = (
        abs(a) * magnitude * magnitude
        + abs(b) * magnitude
        + abs(c)
    )

    numerator = abs(evaluate_polynomial(a, b, c, x))

    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf

    return float(numerator / denominator)


def solve_quadratic(a: float, b: float, c: float) -> dict:
    """
    Solve a quadratic equation using high-precision intermediate
    calculations and a cancellation-resistant root formula.
    """

    a, b, c = validate_coefficients(a, b, c)

    with localcontext() as context:
        context.prec = 100

        A, B, C = _decimal_coefficients(a, b, c)

        # Calculate the discriminant without binary-float
        # intermediate rounding.
        D = B * B - Decimal(4) * A * C

        # Convert the discriminant to float for the public result.
        discriminant = float(D)

        if D > 0:
            classification = "Two distinct real roots"

            sqrt_D = D.sqrt()

            # Select the sign to avoid cancellation.
            sign_b = Decimal(1) if B >= 0 else Decimal(-1)

            q = -(B + sign_b * sqrt_D) / Decimal(2)

            root_1 = float(q / A)
            root_2 = float(C / q)

        elif D == 0:
            classification = "Two equal real roots"

            root_1 = float(-B / (Decimal(2) * A))
            root_2 = root_1

        else:
            classification = "Two complex-conjugate roots"

            real_part = -B / (Decimal(2) * A)
            imaginary_part = (-D).sqrt() / (
                Decimal(2) * abs(A)
            )

            root_1 = complex(
                float(real_part),
                float(imaginary_part),
            )

            root_2 = complex(
                float(real_part),
                -float(imaginary_part),
            )

    roots = (root_1, root_2)

    residuals = tuple(
        calculate_residual(a, b, c, root)
        for root in roots
    )

    scaled_residuals = tuple(
        calculate_scaled_residual(a, b, c, root)
        for root in roots
    )

    return {
        "coefficients": (a, b, c),
        "discriminant": discriminant,
        "classification": classification,
        "roots": roots,
        "residuals": residuals,
        "scaled_residuals": scaled_residuals,
    }


def main():
    """Run a demonstration of the quadratic solver."""

    a, b, c = 1.0, -5.0, 6.0
    result = solve_quadratic(a, b, c)

    print("\nQUADRATIC EQUATION SOLVER")
    print("=" * 40)
    print(f"Equation: {a}x² + ({b})x + ({c}) = 0")
    print(f"Discriminant: {result['discriminant']}")
    print(f"Classification: {result['classification']}")
    print(f"Roots: {result['roots']}")
    print(f"Absolute residuals: {result['residuals']}")
    print(f"Scaled residuals: {result['scaled_residuals']}")


if __name__ == "__main__":
    main()
