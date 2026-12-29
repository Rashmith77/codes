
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


def test_huge_integer_coefficient_conversion_overflow():
    with pytest.raises(OverflowError, match="Coefficient"):
        evaluate_polynomial([10**10000, 1], 2)


def test_huge_integer_evaluation_point_conversion_overflow():
    with pytest.raises(OverflowError, match="Evaluation point"):
        evaluate_polynomial([1, 1], 10**10000)


def test_fma_improves_cancellation_precision():
    import math

    if not hasattr(math, "fma"):
        pytest.skip("math.fma is unavailable.")

    result = evaluate_polynomial(
        [1e16, -1e16],
        1.0000000000000002,
    )

    assert result == math.fma(
        1e16,
        1.0000000000000002,
        -1e16,
    )
    assert result != 0.0


def test_fma_overflow_is_detected():
    if not hasattr(__import__("math"), "fma"):
        pytest.skip("math.fma is unavailable.")

    with pytest.raises(OverflowError):
        evaluate_polynomial([1e308, 1e308], 2.0)


def test_small_result_underflow_is_finite():
    result = evaluate_polynomial(
        [1e-308, 0.0],
        1e-308,
    )

    assert result == 0.0
