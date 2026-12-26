
import pytest

from src.polynomial.polynomial_evaluator import evaluate_polynomial


def test_cubic_polynomial():
    """Test evaluation of a cubic polynomial."""
    assert evaluate_polynomial([2, -3, 4, -5], 2) == pytest.approx(7.0)


def test_quadratic_polynomial():
    """Test evaluation of a quadratic polynomial."""
    assert evaluate_polynomial([1, -5, 6], 2) == pytest.approx(0.0)


def test_linear_polynomial():
    """Test evaluation of a linear polynomial."""
    assert evaluate_polynomial([3, -6], 2) == pytest.approx(0.0)


def test_constant_polynomial():
    """Test evaluation of a constant polynomial."""
    assert evaluate_polynomial([5], 100) == pytest.approx(5.0)


def test_zero_polynomial():
    """Test evaluation of the zero polynomial."""
    assert evaluate_polynomial([0, 0, 0], 10) == pytest.approx(0.0)


def test_negative_evaluation_point():
    """Test evaluation at a negative x."""
    assert evaluate_polynomial([1, 2, 1], -1) == pytest.approx(0.0)


def test_empty_coefficients_rejected():
    with pytest.raises(ValueError):
        evaluate_polynomial([], 2)


def test_boolean_coefficient_rejected():
    with pytest.raises(TypeError):
        evaluate_polynomial([1, True, 2], 2)


def test_non_finite_coefficient_rejected():
    with pytest.raises(ValueError):
        evaluate_polynomial([1, float("inf"), 2], 2)


def test_non_real_evaluation_point_rejected():
    with pytest.raises(TypeError):
        evaluate_polynomial([1, 2, 3], 2 + 1j)


def test_non_finite_evaluation_point_rejected():
    with pytest.raises(ValueError):
        evaluate_polynomial([1, 2, 3], float("nan"))


def test_overflow_detected():
    with pytest.raises(OverflowError):
        evaluate_polynomial([1e308, 1e308, 1e308], 1e308)
