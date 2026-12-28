
import pytest
from fractions import Fraction

from src.polynomial.rational_polynomial_solver import (
    solve_rational_polynomial,
)

def test_three_distinct_rational_roots():
    result = solve_rational_polynomial([1, -4, 1, 6])

    assert result["rational_roots"] == [
        Fraction(-1), Fraction(2), Fraction(3)
    ]
    assert result["complete"] is True
    assert result["remaining_degree"] == 0


def test_repeated_rational_root():
    result = solve_rational_polynomial([1, -3, 0, 4])

    assert result["rational_roots"] == [
        Fraction(-1), Fraction(2), Fraction(2)
    ]
    assert result["complete"] is True


def test_irrational_roots_remain():
    result = solve_rational_polynomial([1, 0, -2, 0])

    assert result["rational_roots"] == [Fraction(0)]
    assert result["remaining_polynomial_coefficients"] == [
        Fraction(1), Fraction(0), Fraction(-2)
    ]
    assert result["remaining_degree"] == 2
    assert result["complete"] is False


def test_fractional_rational_roots():
    # 2x^2 - 3x + 1 = (2x - 1)(x - 1)
    result = solve_rational_polynomial([2, -3, 1])

    assert result["rational_roots"] == [
        Fraction(1, 2), Fraction(1)
    ]
    assert result["complete"] is True


def test_invalid_coefficients():
    with pytest.raises(TypeError):
        solve_rational_polynomial([1, 2.5, 3])


def test_zero_leading_coefficient():
    with pytest.raises(ValueError):
        solve_rational_polynomial([0, 2, 3])


def test_constant_polynomial_rejected():
    with pytest.raises(ValueError):
        solve_rational_polynomial([5])


def test_repeated_zero_root():
    """Extract zero roots with their correct multiplicity."""
    result = solve_rational_polynomial([1, 0, 0, 0])

    assert result["rational_roots"] == [
        Fraction(0), Fraction(0), Fraction(0)
    ]
    assert result["remaining_polynomial_coefficients"] == [
        Fraction(1)
    ]
    assert result["complete"] is True


def test_negative_leading_coefficient():
    """Discover rational roots when the leading coefficient is negative."""
    result = solve_rational_polynomial([-1, 3, -2])

    assert set(result["rational_roots"]) == {
        Fraction(1), Fraction(2)
    }
    assert result["remaining_degree"] == 0
    assert result["complete"] is True


def test_polynomial_without_rational_roots():
    """Preserve a polynomial when no rational roots are found."""
    result = solve_rational_polynomial([1, 0, -2])

    assert result["rational_roots"] == []
    assert result["remaining_polynomial_coefficients"] == [
        Fraction(1), Fraction(0), Fraction(-2)
    ]
    assert result["remaining_degree"] == 2
    assert result["complete"] is False



def test_linear_polynomial_with_extremely_large_coefficients():
    """Solve a linear polynomial without divisor enumeration."""
    huge = 10**400

    result = solve_rational_polynomial([huge, -huge])

    assert result["rational_roots"] == [Fraction(1)]
    assert result["complete"] is True
    assert result["remaining_degree"] == 0


def test_linear_polynomial_with_extremely_large_root():
    """Return an exact root even when it is too large for a float."""
    huge = 10**400

    result = solve_rational_polynomial([1, -huge])

    assert result["rational_roots"] == [Fraction(huge)]
    assert result["complete"] is True
    assert result["remaining_degree"] == 0
