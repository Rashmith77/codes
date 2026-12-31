import csv
import json

from src.root_finding.scientific_validation.unified_comparison import (
    run_unified_comparison,
)
from src.root_finding.scientific_validation.unified_reporting import (
    export_unified_csv,
    export_unified_json,
)


def test_export_unified_json(tmp_path):
    runs = run_unified_comparison()
    output = tmp_path / "reports" / "unified.json"

    returned_path = export_unified_json(runs, output)

    assert returned_path == output
    assert output.exists()

    data = json.loads(output.read_text(encoding="utf-8"))

    assert len(data) == 5
    assert sum(len(run["method_results"]) for run in data) == 70


def test_export_unified_csv(tmp_path):
    runs = run_unified_comparison()
    output = tmp_path / "reports" / "unified.csv"

    returned_path = export_unified_csv(runs, output)

    assert returned_path == output
    assert output.exists()

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 70
    assert {row["source"] for row in rows} == {"project", "scipy"}


def test_unified_json_preserves_missing_iteration_counts(tmp_path):
    runs = run_unified_comparison()
    output = tmp_path / "unified.json"

    export_unified_json(runs, output)

    data = json.loads(output.read_text(encoding="utf-8"))

    scipy_fixed_point = [
        result
        for run in data
        for result in run["method_results"]
        if result["source"] == "scipy"
        and result["method"] == "Fixed-Point (SciPy)"
    ]

    assert len(scipy_fixed_point) == 5
    assert all(result["iterations"] is None for result in scipy_fixed_point)


def test_unified_csv_preserves_missing_iteration_counts(tmp_path):
    runs = run_unified_comparison()
    output = tmp_path / "unified.csv"

    export_unified_csv(runs, output)

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    scipy_fixed_point = [
        row
        for row in rows
        if row["source"] == "scipy"
        and row["method"] == "Fixed-Point (SciPy)"
    ]

    assert len(scipy_fixed_point) == 5
    assert all(row["iterations"] == "" for row in scipy_fixed_point)
