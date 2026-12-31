import csv
import json

from src.root_finding.scientific_validation.scipy_benchmark import (
    run_all_scipy_benchmarks,
)
from src.root_finding.scientific_validation.scipy_benchmark_reporting import (
    export_scipy_benchmark_csv,
    export_scipy_benchmark_json,
)


def test_export_scipy_benchmark_json(tmp_path):
    runs = run_all_scipy_benchmarks()
    output = tmp_path / "reports" / "scipy_benchmarks.json"

    returned_path = export_scipy_benchmark_json(runs, output)

    assert returned_path == output
    assert output.exists()

    data = json.loads(output.read_text(encoding="utf-8"))
    assert len(data) == 5
    assert sum(len(run["method_results"]) for run in data) == 35


def test_export_scipy_benchmark_csv(tmp_path):
    runs = run_all_scipy_benchmarks()
    output = tmp_path / "reports" / "scipy_benchmarks.csv"

    returned_path = export_scipy_benchmark_csv(runs, output)

    assert returned_path == output
    assert output.exists()

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 35
    assert {row["benchmark_id"] for row in rows} == {
        "linear",
        "quadratic",
        "cubic",
        "exponential",
        "multiple_root",
    }
