"""
Module: quadratic_solver.py

Purpose:
    Solve quadratic equations with improved numerical accuracy.

Equation:
    a*x**2 + b*x + c = 0

Methods:
    - Input validation
    - Exact discriminant calculation for binary-float inputs
    - Cancellation-resistant real-root calculation
    - Complex-conjugate root calculation
    - Absolute and normalized residual verification
"""

import math
from decimal import Decimal, localcontext
from fractions import Fraction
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
    """Convert binary floats to their exact Decimal representations."""
    return (
        Decimal.from_float(a),
        Decimal.from_float(b),
        Decimal.from_float(c),
    )


def _exact_discriminant(a, b, c):
    """Calculate b² - 4ac exactly for the supplied binary floats."""

    A = Fraction.from_float(a)
    B = Fraction.from_float(b)
    C = Fraction.from_float(c)

    return B * B - 4 * A * C


def _calculate_decimal_discriminant(a, b, c):
    """
    Convert the exact Fraction discriminant to Decimal.

    This prevents separate rounded calculations of b² and 4ac
    from incorrectly changing the discriminant's sign.
    """

    exact = _exact_discriminant(a, b, c)

    with localcontext() as context:
        context.prec = 100

        return (
            Decimal(exact.numerator)
            / Decimal(exact.denominator)
        )


def _serialize_exact_fraction(value):
    """Return an exact fraction as JSON-compatible integers."""

    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
    }


def calculate_discriminant(a: float, b: float, c: float) -> float:
    """
    Calculate the discriminant.

    Returns infinity or zero if the exact result cannot be represented
    as a nonzero finite Python float.
    """

    a, b, c = validate_coefficients(a, b, c)
    exact = _exact_discriminant(a, b, c)

    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def evaluate_polynomial(a: float, b: float, c: float, x: complex):
    """Evaluate P(x) = ax² + bx + c using Horner's method."""
    return (a * x + b) * x + c


def _exact_polynomial_residual_squared(a, b, c, root):
    """
    Evaluate |P(root)|² exactly for the supplied binary-float
    coefficients and the returned floating-point root.
    """

    z = complex(root)

    A = Fraction.from_float(a)
    B = Fraction.from_float(b)
    C = Fraction.from_float(c)

    X = Fraction.from_float(z.real)
    Y = Fraction.from_float(z.imag)

    real_part = A * (X * X - Y * Y) + B * X + C
    imag_part = 2 * A * X * Y + B * Y

    return real_part * real_part + imag_part * imag_part


def _fraction_to_decimal(value):
    """Convert a Fraction to Decimal using the active context."""

    return Decimal(value.numerator) / Decimal(value.denominator)


def calculate_residual(a: float, b: float, c: float, root: complex):
    """
    Calculate the absolute polynomial residual.

    Exact Fraction arithmetic evaluates the polynomial without
    intermediate floating-point cancellation.
    """

    residual_squared = _exact_polynomial_residual_squared(
        a, b, c, root
    )

    with localcontext() as context:
        context.prec = 100
        residual = _fraction_to_decimal(residual_squared).sqrt()

        try:
            return float(residual)
        except OverflowError:
            return math.inf


def calculate_scaled_residual(
    a: float,
    b: float,
    c: float,
    root: complex,
):
    """
    Calculate the normalized polynomial residual.

    The polynomial numerator is evaluated exactly using Fraction.
    Decimal arithmetic is used for square roots and normalization.
    """

    z = complex(root)

    residual_squared = _exact_polynomial_residual_squared(
        a, b, c, z
    )

    with localcontext() as context:
        context.prec = 100

        numerator = _fraction_to_decimal(
            residual_squared
        ).sqrt()

        A = Decimal.from_float(a)
        B = Decimal.from_float(b)
        C = Decimal.from_float(c)

        X = Decimal.from_float(z.real)
        Y = Decimal.from_float(z.imag)

        magnitude_squared = X * X + Y * Y
        magnitude = magnitude_squared.sqrt()

        denominator = (
            abs(A) * magnitude_squared
            + abs(B) * magnitude
            + abs(C)
        )

        if denominator == 0:
            return 0.0 if numerator == 0 else math.inf

        return float(numerator / denominator)


def _finite_root(value):
    """Convert a calculated root to float and reject overflow."""

    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise OverflowError(
            "A calculated root cannot be represented as a finite float."
        ) from exc

    if not math.isfinite(result):
        raise OverflowError(
            "A calculated root cannot be represented as a finite float."
        )

    return result


def solve_quadratic(a: float, b: float, c: float) -> dict:
    """
    Solve a quadratic equation using exact discriminant classification
    and a cancellation-resistant root formula.
    """

    a, b, c = validate_coefficients(a, b, c)

    exact_D = _exact_discriminant(a, b, c)

    try:
        discriminant = float(exact_D)
    except OverflowError:
        discriminant = math.inf if exact_D > 0 else -math.inf

    with localcontext() as context:
        context.prec = 100

        A, B, C = _decimal_coefficients(a, b, c)

        # Use the exact discriminant sign for classification.
        # Decimal arithmetic is used for root calculations.
        D = _calculate_decimal_discriminant(a, b, c)

        if exact_D > 0:
            classification = "Two distinct real roots"

            sqrt_D = D.sqrt()

            sign_b = Decimal(1) if B >= 0 else Decimal(-1)
            q = -(B + sign_b * sqrt_D) / Decimal(2)

            root_1 = _finite_root(q / A)
            root_2 = _finite_root(C / q)

        elif exact_D == 0:
            classification = "Two equal real roots"

            root_1 = _finite_root(-B / (Decimal(2) * A))
            root_2 = root_1

        else:
            classification = "Two complex-conjugate roots"

            real_part = -B / (Decimal(2) * A)
            imaginary_part = (-D).sqrt() / (
                Decimal(2) * abs(A)
            )

            real_value = _finite_root(real_part)
            imaginary_value = _finite_root(imaginary_part)

            root_1 = complex(real_value, imaginary_value)
            root_2 = complex(real_value, -imaginary_value)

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
        "discriminant_exact": _serialize_exact_fraction(exact_D),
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
    print(f"Exact discriminant: {result['discriminant_exact']}")
    print(f"Classification: {result['classification']}")
    print(f"Roots: {result['roots']}")
    print(f"Absolute residuals: {result['residuals']}")
    print(f"Scaled residuals: {result['scaled_residuals']}")


if __name__ == "__main__":
    main()
