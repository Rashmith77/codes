"""Tests for numerical JSON and CSV export."""

import csv
import json

import numpy as np
import pytest

from src.linear_algebra_pipeline.data_export import (
    export_demonstrations,
    flatten_for_csv,
    to_json_compatible,
    write_csv,
    write_json,
)


def test_numpy_array_preserves_shape_and_dtype():
    array = np.array([[1.0, 2.0], [3.0, 4.0]])

    result = to_json_compatible(array)

    assert result["__type__"] == "ndarray"
    assert result["shape"] == [2, 2]
    assert result["dtype"] == "float64"
    assert result["data"] == [[1.0, 2.0], [3.0, 4.0]]


def test_complex_array_preserves_real_and_imaginary_parts():
    array = np.array([1.0 + 2.0j, 3.0 - 4.0j])

    result = to_json_compatible(array)

    assert result["dtype"] == "complex128"
    assert result["data"][0]["real"] == 1.0
    assert result["data"][0]["imag"] == 2.0
    assert result["data"][1]["real"] == 3.0
    assert result["data"][1]["imag"] == -4.0


def test_numpy_scalar_conversion():
    assert to_json_compatible(np.int64(5)) == 5
    assert to_json_compatible(np.float64(2.5)) == 2.5
    assert to_json_compatible(np.bool_(True)) is True


def test_non_finite_values_are_explicit():
    result = to_json_compatible({
        "nan": float("nan"),
        "positive": float("inf"),
        "negative": float("-inf"),
    })

    assert result["nan"]["value"] == "NaN"
    assert result["positive"]["value"] == "Infinity"
    assert result["negative"]["value"] == "-Infinity"


def test_json_export_is_valid_and_readable(tmp_path):
    data = {
        "matrix": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "eigenvalue": 2.0 + 3.0j,
    }

    output = tmp_path / "results.json"
    write_json(data, output)

    loaded = json.loads(output.read_text(encoding="utf-8"))

    assert loaded["matrix"]["shape"] == [2, 2]
    assert loaded["eigenvalue"]["real"] == 2.0
    assert loaded["eigenvalue"]["imag"] == 3.0


def test_csv_export_contains_flattened_records(tmp_path):
    data = {
        "verification": {
            "passed": True,
            "error": 1e-12,
        },
        "matrix": np.eye(2),
    }

    output = tmp_path / "results.csv"
    write_csv(data, output)

    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    paths = {row["path"] for row in rows}

    assert "verification.passed" in paths
    assert "verification.error" in paths
    assert "matrix" in paths


def test_csv_flattening_preserves_array_metadata():
    rows = flatten_for_csv({
        "matrix": np.eye(3),
    })

    assert len(rows) == 1
    assert "ndarray:float64:(3, 3)" == rows[0]["value_type"]


def test_unsupported_objects_raise_type_error():
    with pytest.raises(TypeError):
        to_json_compatible(object())


def test_export_demonstrations_creates_both_files(tmp_path):
    results = {
        "verification": {
            "summary": {
                "total_checks": 1,
                "passed_checks": 1,
                "failed_checks": 0,
                "all_passed": True,
            }
        }
    }

    report = export_demonstrations(
        results,
        tmp_path,
        "test_run",
    )

    assert report["json_path"].is_file()
    assert report["csv_path"].is_file()
    assert report["json_size_bytes"] > 0
    assert report["csv_size_bytes"] > 0
