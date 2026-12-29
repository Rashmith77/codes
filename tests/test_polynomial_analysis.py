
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


def test_exact_reconstruction_with_distinct_roots():
    """Reconstruct a polynomial with three distinct rational roots."""
    result = analyze_polynomial([1, -4, 1, 6])

    assert result["reconstruction"]["verified"] is True
    assert result["reconstruction"]["reconstructed_coefficients"] == [
        Fraction(1), Fraction(-4), Fraction(1), Fraction(6)
    ]
    assert len(result["factorization"]["linear_factors"]) == 3


def test_exact_reconstruction_with_repeated_roots():
    """Preserve repeated-root multiplicities in factorization."""
    result = analyze_polynomial([1, -4, 5, -2])

    assert result["factorization"]["linear_factors"] == [
        {"root": Fraction(1), "multiplicity": 2},
        {"root": Fraction(2), "multiplicity": 1},
    ]
    assert result["reconstruction"]["verified"] is True


def test_exact_reconstruction_with_fractional_root():
    """Reconstruct a polynomial with a non-integer rational root."""
    result = analyze_polynomial([2, -1])

    assert result["factorization"]["linear_factors"] == [
        {"root": Fraction(1, 2), "multiplicity": 1},
    ]
    assert result["factorization"]["remaining_factor"] == [
        Fraction(2)
    ]
    assert result["reconstruction"]["verified"] is True


def test_exact_reconstruction_with_unresolved_factor():
    """Preserve an unresolved factor without claiming it has no roots."""
    result = analyze_polynomial([1, 0, -2, 0])

    assert result["rational_roots"] == [
        {"value": Fraction(0), "multiplicity": 1}
    ]
    assert result["factorization"]["remaining_factor"] == [
        Fraction(1), Fraction(0), Fraction(-2)
    ]
    assert result["reconstruction"]["verified"] is True
    assert result["complete"] is False


def test_exact_reconstruction_with_negative_leading_coefficient():
    """Preserve the original negative leading coefficient."""
    result = analyze_polynomial([-1, 3, -2])

    assert result["reconstruction"]["verified"] is True
    assert result["reconstruction"]["reconstructed_coefficients"] == [
        Fraction(-1), Fraction(3), Fraction(-2)
    ]


def test_exact_reconstruction_with_repeated_zero_roots():
    """Reconstruct a polynomial containing repeated zero roots."""
    result = analyze_polynomial([1, -2, 0, 0, 0])

    assert result["factorization"]["linear_factors"] == [
        {"root": Fraction(0), "multiplicity": 3},
        {"root": Fraction(2), "multiplicity": 1},
    ]
    assert result["reconstruction"]["verified"] is True


def test_normalized_residual_is_reported():
    """Every extracted root has a finite normalized residual."""
    result = analyze_polynomial([1, -4, 1, 6])

    for item in result["verification"]:
        assert "normalized_residual" in item
        assert 0.0 <= item["normalized_residual"] <= 1.0


def test_normalized_residual_for_exact_root_is_zero():
    """Exactly representable roots produce zero numerical residual."""
    result = analyze_polynomial([1, -3, 2])

    assert all(
        item["normalized_residual"] == 0.0
        for item in result["verification"]
    )


def test_normalized_residual_with_fractional_root():
    """Fractional rational roots retain normalized verification."""
    result = analyze_polynomial([2, -1])

    item = result["verification"][0]

    assert item["root"] == Fraction(1, 2)
    assert item["normalized_residual"] == 0.0


def test_normalized_residual_for_repeated_roots():
    """Repeated roots retain their normalized residual entries."""
    result = analyze_polynomial([1, -4, 5, -2])

    assert len(result["verification"]) == 2
    assert all(
        item["normalized_residual"] >= 0.0
        for item in result["verification"]
    )


def test_normalized_residual_with_inexact_float_root():
    """An inexact floating-point root produces a finite residual."""
    result = analyze_polynomial([10, -1])

    item = result["verification"][0]

    assert item["root"] == Fraction(1, 10)
    assert item["absolute_residual"] > 0.0
    assert 0.0 < item["normalized_residual"] <= 1.0


def test_distinct_rational_root_count():
    result = analyze_polynomial([1, -6, 11, -6])

    assert result["distinct_rational_root_count"] == 3


def test_total_rational_root_multiplicity():
    result = analyze_polynomial([1, -4, 5, -2])

    assert result["total_rational_root_multiplicity"] == 3


def test_repeated_rational_root_flag():
    result = analyze_polynomial([1, -4, 5, -2])

    assert result["has_repeated_rational_roots"] is True


def test_no_repeated_rational_root_flag():
    result = analyze_polynomial([1, -6, 11, -6])

    assert result["has_repeated_rational_roots"] is False


def test_unresolved_factor_flag():
    result = analyze_polynomial([1, 0, 1])

    assert result["has_unresolved_factor"] is True


def test_no_unresolved_factor_flag():
    result = analyze_polynomial([1, -3, 2])

    assert result["has_unresolved_factor"] is False


def test_root_multiplicity_and_remaining_degree_match_degree():
    result = analyze_polynomial([1, -4, 5, -2])

    assert (
        result["total_rational_root_multiplicity"]
        + result["remaining_degree"]
        == result["degree"]
    )
