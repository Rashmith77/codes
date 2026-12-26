
import pytest
from fractions import Fraction

from src.polynomial.rational_root_candidates import (
    positive_divisors,
    rational_root_candidates,
)


def test_positive_divisors():
    assert positive_divisors(6) == [1, 2, 3, 6]


def test_integer_polynomial_candidates():
    result = rational_root_candidates([1, -4, 1, 6])

    expected = [
        Fraction(-6), Fraction(-3), Fraction(-2),
        Fraction(-1), Fraction(1), Fraction(2),
        Fraction(3), Fraction(6)
    ]

    assert result == expected


def test_fractional_candidates():
    result = rational_root_candidates([2, -5, -4, 3])

    assert Fraction(1, 2) in result
    assert Fraction(-1, 2) in result


def test_zero_constant_rejected():
    with pytest.raises(ValueError):
        rational_root_candidates([1, 2, 0])


def test_zero_leading_coefficient_rejected():
    with pytest.raises(ValueError):
        rational_root_candidates([0, 2, 3])


def test_non_integer_coefficients_rejected():
    with pytest.raises(TypeError):
        rational_root_candidates([1.5, 2, 3])


def test_invalid_polynomial_degree():
    with pytest.raises(ValueError):
        rational_root_candidates([5])


def test_zero_divisor_input():
    with pytest.raises(ValueError):
        positive_divisors(0)


def test_boolean_divisor_input_rejected():
    """Boolean values must not be accepted as integer inputs."""
    with pytest.raises(TypeError):
        positive_divisors(True)


def test_float_divisor_input_rejected():
    """Floating-point values must not be accepted as divisors input."""
    with pytest.raises(TypeError):
        positive_divisors(36.0)


def test_string_divisor_input_rejected():
    """String values must not be accepted as divisors input."""
    with pytest.raises(TypeError):
        positive_divisors("36")


def test_boolean_polynomial_coefficient_rejected():
    """Boolean values must not be accepted as polynomial coefficients."""
    with pytest.raises(TypeError):
        rational_root_candidates([1, True, 2])
