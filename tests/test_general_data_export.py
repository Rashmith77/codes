
import csv
import json
from fractions import Fraction

import pytest

from src.polynomial.general_data_export import export_polynomial_results


def test_json_and_csv_export(tmp_path):
    result = {
        "coefficients": [1, -6, 11, -6],
        "degree": 3,
        "roots": [1, 2, 3],
        "classification": "three distinct real roots",
        "complete": True,
    }

    paths = export_polynomial_results(result, tmp_path)

    assert paths["json_path"].is_file()
    assert paths["csv_path"].is_file()

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["coefficients"] == [1, -6, 11, -6]
    assert exported["roots"] == [1, 2, 3]

    with paths["csv_path"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert rows[0]["root_real"] == "1.0"


def test_exact_fraction_export(tmp_path):
    result = {
        "coefficients": [2, -1],
        "degree": 1,
        "roots": [Fraction(1, 2)],
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["roots"][0]["numerator"] == 1
    assert exported["roots"][0]["denominator"] == 2

    with paths["csv_path"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["root_exact"] == "1/2"


def test_complex_root_export(tmp_path):
    result = {
        "coefficients": [1, 0, 1],
        "degree": 2,
        "roots": [complex(0, 1), complex(0, -1)],
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["csv_path"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["root_type"] == "complex"
    assert float(rows[0]["root_imaginary"]) == 1.0


def test_empty_result_rejected(tmp_path):
    with pytest.raises(ValueError):
        export_polynomial_results({}, tmp_path)


def test_non_dictionary_result_rejected(tmp_path):
    with pytest.raises(TypeError):
        export_polynomial_results([1, 2, 3], tmp_path)


def test_missing_coefficients_rejected(tmp_path):
    with pytest.raises(ValueError):
        export_polynomial_results({"roots": []}, tmp_path)


def test_missing_roots_rejected(tmp_path):
    with pytest.raises(ValueError):
        export_polynomial_results({"coefficients": [1, 2]}, tmp_path)


def test_invalid_roots_type_rejected(tmp_path):
    result = {
        "coefficients": [1, 2],
        "roots": "not a list",
    }

    with pytest.raises(TypeError):
        export_polynomial_results(result, tmp_path)


def test_invalid_filename_rejected(tmp_path):
    result = {
        "coefficients": [1, 2],
        "roots": [],
    }

    with pytest.raises(ValueError):
        export_polynomial_results(
            result,
            tmp_path,
            filename_stem="../outside",
        )


def test_structured_rational_roots_preserve_multiplicity(tmp_path):
    result = {
        "coefficients": [1, -4, 5, -2],
        "degree": 3,
        "rational_roots": [
            {"value": Fraction(1), "multiplicity": 2},
            {"value": Fraction(2), "multiplicity": 1},
        ],
        "classification": "two distinct rational roots",
        "complete": True,
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported_json = json.load(file)

    assert exported_json["rational_roots"][0]["value"]["numerator"] == 1
    assert exported_json["rational_roots"][0]["multiplicity"] == 2

    with paths["csv_path"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert rows[0]["root_exact"] == "1/1"
    assert rows[0]["multiplicity"] == "2"
    assert rows[1]["root_exact"] == "2/1"
    assert rows[1]["multiplicity"] == "1"


def test_empty_structured_rational_roots_export(tmp_path):
    """An empty rational-root list should still produce valid files."""
    result = {
        "coefficients": [1, 0, 1],
        "degree": 2,
        "rational_roots": [],
        "classification": "no rational roots",
        "complete": False,
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["rational_roots"] == []

    with paths["csv_path"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows == []


@pytest.mark.parametrize("multiplicity", [0, -1, 1.5, True])
def test_invalid_multiplicity_rejected(tmp_path, multiplicity):
    """Multiplicity must be a positive integer."""
    result = {
        "coefficients": [1, -2, 1],
        "rational_roots": [
            {
                "value": Fraction(1),
                "multiplicity": multiplicity,
            }
        ],
    }

    with pytest.raises(ValueError):
        export_polynomial_results(result, tmp_path)


@pytest.mark.parametrize("root", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_real_root_rejected(tmp_path, root):
    """Non-finite real roots must not be exported."""
    result = {
        "coefficients": [1, 0, -1],
        "roots": [root],
    }

    with pytest.raises(ValueError):
        export_polynomial_results(result, tmp_path)


def test_extremely_large_real_root_rejected(tmp_path):
    """Extremely large roots must not silently overflow."""
    result = {
        "coefficients": [1, -1],
        "roots": [10**1000],
    }

    with pytest.raises((ValueError, OverflowError)):
        export_polynomial_results(result, tmp_path)



def test_integer_types_preserved_in_json(tmp_path):
    """Integer values must remain JSON integers."""
    result = {
        "coefficients": [1, -4, 5, -2],
        "degree": 3,
        "rational_roots": [
            {"value": Fraction(1), "multiplicity": 2},
            {"value": Fraction(2), "multiplicity": 1},
        ],
        "classification": "two distinct rational roots",
        "complete": True,
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["coefficients"] == [1, -4, 5, -2]
    assert all(type(value) is int for value in exported["coefficients"])
    assert type(exported["degree"]) is int

    for root in exported["rational_roots"]:
        assert type(root["multiplicity"]) is int


def test_numpy_integer_preserved_in_json(tmp_path):
    """NumPy integer values must be serialized as JSON integers."""
    import numpy as np

    result = {
        "coefficients": [np.int64(1), np.int64(-2)],
        "degree": np.int64(1),
        "roots": [np.int64(2)],
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["coefficients"] == [1, -2]
    assert exported["degree"] == 1
    assert exported["roots"] == [2]

    assert type(exported["degree"]) is int
    assert type(exported["roots"][0]) is int


def test_boolean_preserved_in_json(tmp_path):
    """Boolean values must remain JSON booleans."""
    result = {
        "coefficients": [1, -1],
        "degree": 1,
        "roots": [],
        "complete": True,
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["complete"] is True
    assert type(exported["complete"]) is bool


def test_float_values_remain_floats_in_json(tmp_path):
    """Genuine floating-point measurements must remain floats."""
    result = {
        "coefficients": [1, -2],
        "degree": 1,
        "roots": [2],
        "residual": 1.25e-12,
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    assert exported["residual"] == 1.25e-12
    assert type(exported["residual"]) is float


def test_fraction_preserves_exact_integer_components(tmp_path):
    """Fraction numerator and denominator must remain exact integers."""
    result = {
        "coefficients": [2, -1],
        "degree": 1,
        "roots": [Fraction(1, 2)],
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    fraction_data = exported["roots"][0]

    assert fraction_data["numerator"] == 1
    assert fraction_data["denominator"] == 2
    assert type(fraction_data["numerator"]) is int
    assert type(fraction_data["denominator"]) is int


def test_extremely_large_fraction_preserves_exact_json_value(tmp_path):
    """Large fractions remain exactly serializable without float overflow."""
    large_fraction = Fraction(10**1000, 3)

    result = {
        "coefficients": [1, -1],
        "degree": 1,
        "roots": [large_fraction],
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    fraction_data = exported["roots"][0]

    assert fraction_data["numerator"] == large_fraction.numerator
    assert fraction_data["denominator"] == large_fraction.denominator
    assert fraction_data["decimal_value"] is None

    with paths["csv_path"].open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows[0]["root_exact"] == (
        f"{large_fraction.numerator}/{large_fraction.denominator}"
    )
    assert rows[0]["root_real"] == ""
    assert rows[0]["root_imaginary"] == ""


@pytest.mark.parametrize(
    "coefficients",
    [
        [],
        [1],
        [0, 1],
        [True, 1],
        [1.5, -1],
        ["1", "-1"],
    ],
)
def test_invalid_polynomial_coefficients_rejected(
    tmp_path, coefficients
):
    """Polynomial coefficients must be valid nonzero-leading integers."""
    result = {
        "coefficients": coefficients,
        "roots": [],
    }

    with pytest.raises(ValueError):
        export_polynomial_results(result, tmp_path)


def test_invalid_root_does_not_create_partial_export(tmp_path):
    """Serialization errors must occur before either output file is written."""
    result = {
        "coefficients": [1, -1],
        "roots": [object()],
    }

    with pytest.raises(TypeError, match="Unsupported"):
        export_polynomial_results(result, tmp_path)

    assert not (tmp_path / "polynomial_analysis.json").exists()
    assert not (tmp_path / "polynomial_analysis.csv").exists()


def test_large_fraction_serialization_preserves_small_decimal_value(tmp_path):
    """A large numerator and denominator can still have a finite decimal."""
    fraction = Fraction(10**1000 + 1, 10**1000)

    result = {
        "coefficients": [1, -1],
        "roots": [fraction],
    }

    paths = export_polynomial_results(result, tmp_path)

    with paths["json_path"].open(encoding="utf-8") as file:
        exported = json.load(file)

    fraction_data = exported["roots"][0]

    assert fraction_data["numerator"] == fraction.numerator
    assert fraction_data["denominator"] == fraction.denominator
    assert fraction_data["decimal_value"] == 1.0
