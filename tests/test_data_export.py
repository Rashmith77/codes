
"""
Tests for the quadratic data-export module.
"""

import csv
import json
import pytest

from src.polynomial.quadratic_solver import solve_quadratic
from src.polynomial.data_export import export_quadratic_results


def test_json_and_csv_export(tmp_path):
    """
    Verify that JSON and CSV files are generated
    and contain the expected numerical results.
    """

    result = solve_quadratic(1, -5, 6)

    json_path, csv_path = export_quadratic_results(
        result,
        tmp_path,
    )

    # Verify that both files exist.
    assert json_path.exists()
    assert csv_path.exists()

    # Inspect JSON content.
    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["equation"]["a"] == 1.0
    assert data["discriminant"] == 1.0
    assert data["classification"] == "Two distinct real roots"

    assert data["roots"][0]["real"] == 3.0
    assert data["roots"][1]["real"] == 2.0

    # Inspect CSV content.
    with csv_path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert float(rows[0]["root_1_real"]) == 3.0
    assert float(rows[0]["root_2_real"]) == 2.0


def test_json_export_preserves_exact_discriminant(tmp_path):
    """JSON must preserve the exact discriminant representation."""

    result = solve_quadratic(1e200, -5e200, 6e200)

    json_path, _ = export_quadratic_results(result, tmp_path)

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["discriminant_exact"] == result["discriminant_exact"]


def test_csv_export_preserves_exact_discriminant(tmp_path):
    """CSV must preserve the exact numerator and denominator."""

    result = solve_quadratic(1e200, -5e200, 6e200)

    _, csv_path = export_quadratic_results(result, tmp_path)

    with csv_path.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert int(rows[0]["discriminant_exact_numerator"]) == (
        result["discriminant_exact"]["numerator"]
    )

    assert int(rows[0]["discriminant_exact_denominator"]) == (
        result["discriminant_exact"]["denominator"]
    )

def test_json_export_is_strict_for_overflowed_discriminant(tmp_path):
    """JSON must represent overflow using null and a status field."""

    result = solve_quadratic(1e200, -5e200, 6e200)
    json_path, _ = export_quadratic_results(result, tmp_path)

    def reject_nonstandard_constant(value):
        raise ValueError(f"Non-standard JSON constant: {value}")

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file, parse_constant=reject_nonstandard_constant)

    assert data["discriminant"] is None
    assert data["discriminant_status"] == "positive_overflow"
    assert data["discriminant_exact"] == result["discriminant_exact"]



def test_non_finite_quadratic_root_is_rejected():
    """Quadratic root serialization must reject NaN and infinity."""
    import pytest
    from src.polynomial.data_export import _serialize_root

    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            _serialize_root(complex(value, 0))


def test_huge_integer_float_conversion_reports_overflow():
    """Huge integers must receive an explicit overflow status."""
    from src.polynomial.data_export import _serialize_finite_float

    value, status = _serialize_finite_float(10**1000)

    assert value is None
    assert status == "positive_overflow"


def test_negative_huge_integer_float_conversion_reports_overflow():
    """Negative huge integers must receive a negative overflow status."""
    from src.polynomial.data_export import _serialize_finite_float

    value, status = _serialize_finite_float(-(10**1000))

    assert value is None
    assert status == "negative_overflow"


def test_invalid_coefficient_shapes_rejected(tmp_path):
    import pytest

    result = solve_quadratic(1, -5, 6)
    for coefficients in ([1, 2], [1, 2, 3, 4], "123"):
        malformed = {**result, "coefficients": coefficients}
        with pytest.raises(ValueError):
            export_quadratic_results(malformed, tmp_path)


@pytest.mark.parametrize("coefficient", [True, "1", float("nan"), float("inf")])
def test_invalid_coefficients_rejected(tmp_path, coefficient):
    import pytest

    result = solve_quadratic(1, -5, 6)
    malformed = {**result, "coefficients": [coefficient, -5, 6]}
    with pytest.raises((TypeError, ValueError)):
        export_quadratic_results(malformed, tmp_path)


def test_invalid_root_shape_rejected(tmp_path):
    import pytest

    result = solve_quadratic(1, -5, 6)
    with pytest.raises(ValueError):
        export_quadratic_results({**result, "roots": [1]}, tmp_path)


def test_invalid_residual_shape_rejected(tmp_path):
    import pytest

    result = solve_quadratic(1, -5, 6)
    with pytest.raises(ValueError):
        export_quadratic_results({**result, "residuals": [0]}, tmp_path)


def test_negative_residual_rejected(tmp_path):
    import pytest

    result = solve_quadratic(1, -5, 6)
    with pytest.raises(ValueError, match="negative"):
        export_quadratic_results({**result, "residuals": [-1, 0]}, tmp_path)


def test_invalid_exact_discriminant_rejected(tmp_path):
    import pytest

    result = solve_quadratic(1, -5, 6)
    malformed = {**result, "discriminant_exact": {"numerator": 4, "denominator": 0}}
    with pytest.raises(ValueError, match="denominator"):
        export_quadratic_results(malformed, tmp_path)


def test_csv_contains_residual_status_columns(tmp_path):
    result = solve_quadratic(1, -5, 6)
    _, csv_path = export_quadratic_results(result, tmp_path)

    with csv_path.open(encoding="utf-8") as file:
        row = next(csv.DictReader(file))

    assert row["residual_1_status"] == "zero"
    assert row["residual_2_status"] == "zero"


def test_validation_failure_preserves_existing_exports(tmp_path):
    import pytest

    result = solve_quadratic(1, -5, 6)
    json_path, csv_path = export_quadratic_results(result, tmp_path)
    original_json = json_path.read_bytes()
    original_csv = csv_path.read_bytes()

    malformed = {**result, "coefficients": [0, -5, 6]}
    with pytest.raises(ValueError):
        export_quadratic_results(malformed, tmp_path)

    assert json_path.read_bytes() == original_json
    assert csv_path.read_bytes() == original_csv
