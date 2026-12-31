import csv
import json

from src.root_finding.comparison import compare_root_finding_methods
from src.root_finding_pipeline.data_export import (
    export_comparison_csv,
    export_comparison_json,
)


def benchmark_function(x):
    return x**3 - x - 2


def benchmark_fixed_point(x):
    return (x + 2) ** (1 / 3)


def create_comparison():
    return compare_root_finding_methods(
        f=benchmark_function,
        interval=(1.0, 2.0),
        fixed_point_g=benchmark_fixed_point,
        newton_x0=1.5,
        derivative=lambda x: 3 * x**2 - 1,
        secant_x0=1.0,
        secant_x1=2.0,
        reference_root=1.5213797068045676,
    )


def test_json_export_preserves_all_methods_and_histories(tmp_path):
    comparison = create_comparison()
    output = tmp_path / "data" / "comparison.json"

    returned_path = export_comparison_json(comparison, output)

    assert returned_path == output
    assert output.exists()

    data = json.loads(output.read_text(encoding="utf-8"))

    assert len(data) == 7
    assert set(data) == {
        "Bisection",
        "Regula Falsi",
        "Fixed-Point",
        "Newton-Raphson",
        "Secant",
        "Brent",
        "Ridder",
    }

    for item in data.values():
        assert item["converged"] is True
        assert "history" in item["result"]


def test_csv_export_contains_expected_fields(tmp_path):
    comparison = create_comparison()
    output = tmp_path / "data" / "comparison.csv"

    returned_path = export_comparison_csv(comparison, output)

    assert returned_path == output
    assert output.exists()

    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 7

    expected_fields = {
        "method",
        "root",
        "absolute_error",
        "absolute_residual",
        "iterations",
        "function_evaluations",
        "derivative_evaluations",
        "converged",
        "status",
    }

    assert set(rows[0]) == expected_fields
    assert all(row["converged"] == "True" for row in rows)


def test_exports_create_parent_directories(tmp_path):
    comparison = create_comparison()

    json_path = tmp_path / "nested" / "json" / "result.json"
    csv_path = tmp_path / "nested" / "csv" / "result.csv"

    export_comparison_json(comparison, json_path)
    export_comparison_csv(comparison, csv_path)

    assert json_path.is_file()
    assert csv_path.is_file()
