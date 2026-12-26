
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
