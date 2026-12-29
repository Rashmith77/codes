
import pytest

from src.polynomial.synthetic_division import synthetic_division


def test_cubic_division():
    result = synthetic_division([1, -4, 1, 6], 2)

    assert result["quotient_coefficients"] == [1, -2, -3]
    assert result["remainder"] == 0
    assert result["is_root"] is True


def test_non_root_candidate():
    result = synthetic_division([1, -4, 1, 6], 4)

    assert result["remainder"] == 10
    assert result["is_root"] is False


def test_invalid_polynomial():
    with pytest.raises(ValueError):
        synthetic_division([0, 2, 3], 2)


def test_invalid_coefficients():
    with pytest.raises(TypeError):
        synthetic_division("1,2,3", 2)


def test_constant_polynomial():
    with pytest.raises(ValueError):
        synthetic_division([5], 2)


def test_near_root_with_tolerance():
    result = synthetic_division([1, -1], 1.0000000000001)

    assert result["is_root"] is True
    assert result["absolute_remainder"] > 0
    assert result["normalized_remainder"] < 1e-12


def test_non_root_outside_tolerance():
    result = synthetic_division([1, -1], 2)

    assert result["remainder"] == 1
    assert result["is_root"] is False


def test_negative_tolerance_rejected():
    with pytest.raises(ValueError):
        synthetic_division([1, -1], 1, atol=-1e-5)


def test_invalid_relative_tolerance_rejected():
    with pytest.raises(ValueError):
        synthetic_division([1, -1], 1, rtol=float("nan"))

def test_extremely_large_integer_coefficient_rejected():
    """Reject integers that cannot be represented as finite floats."""
    from src.polynomial.synthetic_division import synthetic_division

    with pytest.raises(ValueError):
        synthetic_division([10**400, 1], 2)


def test_tolerance_threshold_overflow():
    """Raise an error if the relative tolerance threshold overflows."""
    from src.polynomial.synthetic_division import synthetic_division

    with pytest.raises(OverflowError):
        synthetic_division([1e308, 1e308], 1.0, atol=0.0, rtol=1e308)

def test_subnormal_scale_underflow():
    """Handle evaluation-scale underflow without division by zero."""
    result = synthetic_division([5e-324, 0.0], 0.0)

    assert result["evaluation_scale"] == 0.0
    assert result["normalized_remainder"] == 0.0
    assert result["is_root"] is True
