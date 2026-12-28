
import pytest
from fractions import Fraction

from src.polynomial.polynomial_analysis import analyze_polynomial


def test_three_distinct_rational_roots():
    """Test x^3 - 4x^2 + x + 6 = 0."""
    result = analyze_polynomial([1, -4, 1, 6])

    roots = result["rational_roots"]

    assert result["degree"] == 3
    assert [item["value"] for item in roots] == [
        Fraction(-1), Fraction(2), Fraction(3)
    ]
    assert all(item["multiplicity"] == 1 for item in roots)
    assert result["complete"] is True
    assert result["remaining_degree"] == 0


def test_repeated_rational_root():
    """Test (x - 1)^2(x - 2) = 0."""
    result = analyze_polynomial([1, -4, 5, -2])

    roots = {
        item["value"]: item["multiplicity"]
        for item in result["rational_roots"]
    }

    assert roots == {
        Fraction(1): 2,
        Fraction(2): 1,
    }
    assert result["complete"] is True


def test_polynomial_without_rational_roots():
    """Test x^2 + 1 = 0."""
    result = analyze_polynomial([1, 0, 1])

    assert result["rational_roots"] == []
    assert result["remaining_polynomial_coefficients"] == [1, 0, 1]
    assert result["remaining_degree"] == 2
    assert result["complete"] is False

def test_repeated_zero_root():
    """Test x^3(x - 2) = 0."""

    result = analyze_polynomial([1, -2, 0, 0, 0])

    roots = {
        item["value"]: item["multiplicity"]
        for item in result["rational_roots"]
    }

    assert roots == {
        Fraction(0): 3,
        Fraction(2): 1,
    }

def test_fractional_rational_root():
    """Test 2x - 1 = 0."""
    result = analyze_polynomial([2, -1])

    assert result["rational_roots"][0]["value"] == Fraction(1, 2)
    assert result["complete"] is True


def test_root_residual_verification():
    """Check that extracted roots have small numerical residuals."""
    result = analyze_polynomial([1, -4, 1, 6])

    for item in result["verification"]:
        assert item["absolute_residual"] < 1e-10


def test_invalid_empty_coefficients():
    with pytest.raises(ValueError):
        analyze_polynomial([])


def test_invalid_non_integer_coefficients():
    with pytest.raises(TypeError):
        analyze_polynomial([1, 2.5, 3])


def test_boolean_coefficient_rejected():
    with pytest.raises(TypeError):
        analyze_polynomial([True, 2, 3])


def test_zero_leading_coefficient_rejected():
    with pytest.raises(ValueError):
        analyze_polynomial([0, 1, 2])


def test_constant_polynomial_rejected():
    with pytest.raises(ValueError):
        analyze_polynomial([5])


def test_string_input_rejected():
    with pytest.raises(TypeError):
        analyze_polynomial("1,2,3")



def test_analysis_with_extremely_large_coefficients():
    """Exact verification should support coefficients larger than floats."""
    huge = 10**400

    result = analyze_polynomial([huge, -huge])

    assert result["rational_roots"] == [
        {"value": Fraction(1), "multiplicity": 1}
    ]
    assert result["verification"][0]["absolute_residual"] == 0.0
    assert result["complete"] is True


def test_analysis_with_extremely_large_integer_root():
    """A huge exact integer root must not be converted to float."""
    huge = 10**400

    result = analyze_polynomial([1, -huge])

    assert result["rational_roots"] == [
        {"value": Fraction(huge), "multiplicity": 1}
    ]
    assert result["verification"][0]["absolute_residual"] == 0.0
    assert result["complete"] is True
