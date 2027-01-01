import csv
import json

from src.root_finding.scientific_validation.unified_comparison import (
    run_unified_comparison,
)
from src.root_finding.scientific_validation.performance_analysis import (
    analyze_unified_performance,
)
from src.root_finding.scientific_validation.performance_reporting import (
    export_performance_csv,
    export_performance_json,
)


def test_export_performance_json(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "reports" / "performance.json"

    returned = export_performance_json(summaries, output)

    assert returned == output
    assert output.exists()

    data = json.loads(output.read_text(encoding="utf-8"))
    assert len(data) == 14


def test_export_performance_csv(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "reports" / "performance.csv"

    returned = export_performance_csv(summaries, output)

    assert returned == output
    assert output.exists()

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 14
    assert {row["source"] for row in rows} == {"project", "scipy"}


def test_json_preserves_unavailable_iteration_average(tmp_path):
    summaries = analyze_unified_performance(run_unified_comparison())
    output = tmp_path / "performance.json"

    export_performance_json(summaries, output)

    data = json.loads(output.read_text(encoding="utf-8"))
    fixed_point = next(
        item for item in data
        if item["source"] == "scipy"
        and item["method"] == "Fixed-Point (SciPy)"
    )

    assert fixed_point["average_iterations"] is None
    assert fixed_point["iteration_samples"] == 0


def test_empty_exports_are_supported(tmp_path):
    json_path = tmp_path / "empty.json"
    csv_path = tmp_path / "empty.csv"

    export_performance_json((), json_path)
    export_performance_csv((), csv_path)

    assert json.loads(json_path.read_text()) == []

    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert rows == []
