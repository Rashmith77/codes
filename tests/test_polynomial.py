
"""
Test Module: test_polynomial.py

Purpose:
    Automatically verify the correctness of the
    quadratic equation solver.

Testing coverage:
    1. Two distinct real roots.
    2. Two equal real roots.
    3. Two complex-conjugate roots.
    4. Invalid quadratic coefficients.
    5. Non-finite input values.
"""

import math
import pytest

from src.polynomial.quadratic_solver import solve_quadratic


def test_two_distinct_real_roots():
    """Verify an equation with two distinct real roots."""

    # Equation: x² - 5x + 6 = 0
    result = solve_quadratic(1, -5, 6)

    # The roots should be 2 and 3.
    assert sorted(result["roots"]) == [2.0, 3.0]

    # Verify the root classification.
    assert result["classification"] == "Two distinct real roots"


def test_repeated_real_roots():
    """Verify an equation with two equal real roots."""

    # Equation: x² - 6x + 9 = 0
    result = solve_quadratic(1, -6, 9)

    # Both roots should equal 3.
    assert result["roots"] == (3.0, 3.0)

    # Verify the root classification.
    assert result["classification"] == "Two equal real roots"


def test_complex_roots():
    """Verify an equation with complex-conjugate roots."""

    # Equation: x² + 2x + 5 = 0
    result = solve_quadratic(1, 2, 5)

    root_1, root_2 = result["roots"]

    # Expected roots: -1 + 2i and -1 - 2i.
    assert root_1 == pytest.approx(-1 + 2j)
    assert root_2 == pytest.approx(-1 - 2j)

    # Verify the root classification.
    assert result["classification"] == "Two complex-conjugate roots"


def test_zero_quadratic_coefficient():
    """Verify that a = 0 is rejected."""

    with pytest.raises(ValueError):
        solve_quadratic(0, 2, 3)


def test_non_finite_coefficient():
    """Verify that infinite coefficients are rejected."""

    with pytest.raises(ValueError):
        solve_quadratic(1, float("inf"), 3)


def test_invalid_string_coefficient():
    """Verify that non-numeric coefficients are rejected."""

    with pytest.raises(TypeError):
        solve_quadratic("one", 2, 3)


def test_root_residuals():
    """
    Verify that calculated roots satisfy the original equation.

    The absolute residual should be very close to zero
    for this analytically solvable example.
    """

    # Solve x² - 5x + 6 = 0.
    result = solve_quadratic(1, -5, 6)

    # Extract the two residuals.
    residual_1, residual_2 = result["residuals"]

    # Verify both residuals are numerically negligible.
    assert residual_1 < 1e-12
    assert residual_2 < 1e-12


def test_roots_are_invariant_under_coefficient_scaling():
    """Multiplying all coefficients by the same factor preserves roots."""

    original = solve_quadratic(1.0, -5.0, 6.0)
    scaled = solve_quadratic(1e100, -5e100, 6e100)

    assert sorted(original["roots"]) == pytest.approx(
        sorted(scaled["roots"])
    )


def test_nearly_repeated_roots():
    """Verify that two close real roots are not classified as repeated."""

    result = solve_quadratic(1.0, -2.0, 1.0 - 1e-12)

    assert result["classification"] == "Two distinct real roots"

    roots = sorted(result["roots"])

    assert roots[0] == pytest.approx(0.999999, abs=1e-9)
    assert roots[1] == pytest.approx(1.000001, abs=1e-9)


def test_large_coefficient_discriminant_preserves_exact_value():
    """The exact discriminant must survive float overflow."""

    result = solve_quadratic(1e200, -5e200, 6e200)

    assert result["classification"] == "Two distinct real roots"
    assert result["discriminant"] == float("inf")

    exact = result["discriminant_exact"]

    assert isinstance(exact["numerator"], int)
    assert isinstance(exact["denominator"], int)
    assert exact["denominator"] > 0


def test_small_coefficient_discriminant_preserves_exact_value():
    """A nonzero discriminant must not become mathematically zero."""

    result = solve_quadratic(1e-200, -5e-200, 6e-200)

    assert result["classification"] == "Two distinct real roots"
    assert result["discriminant"] == 0.0

    exact = result["discriminant_exact"]

    assert exact["numerator"] != 0
    assert exact["denominator"] > 0


def test_discriminant_exact_representation_is_consistent():
    """The exact discriminant must equal b² - 4ac for input floats."""

    from fractions import Fraction

    a, b, c = 1.0, -5.0, 6.0
    result = solve_quadratic(a, b, c)

    exact = result["discriminant_exact"]

    expected = (
        Fraction.from_float(b) ** 2
        - 4 * Fraction.from_float(a) * Fraction.from_float(c)
    )

    assert Fraction(
        exact["numerator"],
        exact["denominator"],
    ) == expected


def test_unrepresentable_root_raises_overflow_error():
    """The solver must not silently return an infinite root."""

    with pytest.raises(OverflowError):
        solve_quadratic(1e-300, 1e308, 1.0)


def test_solver_never_returns_non_finite_roots():
    """Every successfully returned root must be finite."""

    cases = [
        (1.0, -5.0, 6.0),
        (1e200, -5e200, 6e200),
        (1e-200, -5e-200, 6e-200),
        (1.0, 0.0, 1.0),
    ]

    for coefficients in cases:
        result = solve_quadratic(*coefficients)

        for root in result["roots"]:
            if isinstance(root, complex):
                assert math.isfinite(root.real)
                assert math.isfinite(root.imag)
            else:
                assert math.isfinite(root)

def test_scaled_residuals_are_small_for_large_coefficients():
    """Scaled residuals should remain small for large coefficients."""

    result = solve_quadratic(1e200, -5e200, 6e200)

    assert len(result["scaled_residuals"]) == 2
    assert all(math.isfinite(value) for value in result["scaled_residuals"])
    assert all(value < 1e-14 for value in result["scaled_residuals"])


def test_tiny_coefficients_have_zero_residual_for_exact_roots():
    """Exact roots should not acquire artificial residuals at tiny scales."""

    result = solve_quadratic(1e-200, -5e-200, 6e-200)

    assert result["roots"] == (3.0, 2.0)
    assert result["residuals"] == (0.0, 0.0)
    assert result["scaled_residuals"] == (0.0, 0.0)



def test_severe_cancellation_preserves_small_root():
    """Verify the stable quadratic formula preserves a very small root."""

    result = solve_quadratic(1.0, 1e16, 1.0)

    assert result["classification"] == "Two distinct real roots"

    large_root, small_root = result["roots"]

    assert large_root == pytest.approx(-1e16, rel=1e-15)
    assert small_root == pytest.approx(-1e-16, rel=1e-15)


def test_tiny_positive_discriminant_preserves_distinct_roots():
    """A tiny positive exact discriminant must produce distinct real roots."""

    c = math.nextafter(1.0, 0.0)
    result = solve_quadratic(1.0, 2.0, c)

    assert result["discriminant"] > 0.0
    assert result["classification"] == "Two distinct real roots"

    root_1, root_2 = result["roots"]

    assert root_1 != root_2
    assert root_1 == pytest.approx(-1.0000000105367122)
    assert root_2 == pytest.approx(-0.9999999894632878)


def test_tiny_negative_discriminant_preserves_complex_roots():
    """A tiny negative exact discriminant must produce complex roots."""

    c = math.nextafter(1.0, math.inf)
    result = solve_quadratic(1.0, 2.0, c)

    assert result["discriminant"] < 0.0
    assert result["classification"] == "Two complex-conjugate roots"

    root_1, root_2 = result["roots"]

    assert isinstance(root_1, complex)
    assert isinstance(root_2, complex)
    assert root_1.real == pytest.approx(-1.0)
    assert root_2.real == pytest.approx(-1.0)
    assert root_1.imag == pytest.approx(1.4901161193847656e-08)
    assert root_2.imag == pytest.approx(-1.4901161193847656e-08)


def test_large_scale_repeated_root_preserves_classification():
    """A repeated root must remain repeated at a large coefficient scale."""

    result = solve_quadratic(1e150, -2e150, 1e150)

    assert result["classification"] == "Two equal real roots"
    assert result["roots"] == (1.0, 1.0)
    assert result["discriminant"] == 0.0
    assert result["discriminant_exact"] == {
        "numerator": 0,
        "denominator": 1,
    }
