"""Tests for unified robustness reporting."""

import csv
import json

import pytest

from src.root_finding.scientific_validation.unified_robustness_comparison import (
    run_unified_robustness_comparison,
)
from src.root_finding.scientific_validation.unified_robustness_analysis import (
    analyze_unified_robustness,
)
from src.root_finding.scientific_validation.unified_robustness_reporting import (
    export_robustness_csv,
    export_robustness_json,
)


@pytest.fixture(scope="module")
def metrics():
    runs = run_unified_robustness_comparison()
    return analyze_unified_robustness(runs)


def test_json_export_creates_file(metrics, tmp_path):
    path = export_robustness_json(
        metrics, tmp_path / "reports" / "robustness.json"
    )
    assert path.exists()


def test_json_export_contains_all_results(metrics, tmp_path):
    path = export_robustness_json(
        metrics, tmp_path / "robustness.json"
    )

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    assert data["method_count"] == 14
    assert data["benchmark_count"] == 8
    assert len(data["results"]) == 14


def test_csv_export_contains_all_results(metrics, tmp_path):
    path = export_robustness_csv(
        metrics, tmp_path / "robustness.csv"
    )

    with path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 14


def test_csv_export_contains_expected_fields(metrics, tmp_path):
    path = export_robustness_csv(
        metrics, tmp_path / "robustness.csv"
    )

    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames

    assert "source" in fields
    assert "method" in fields
    assert "success_rate" in fields
    assert "worst_absolute_error" in fields
    assert "stagnation_count" in fields


def test_empty_exports_are_supported(tmp_path):
    json_path = export_robustness_json(
        (), tmp_path / "empty.json"
    )
    csv_path = export_robustness_csv(
        (), tmp_path / "empty.csv"
    )

    assert json_path.exists()
    assert csv_path.exists()

    with json_path.open(encoding="utf-8") as file:
        assert json.load(file)["results"] == []

    with csv_path.open(encoding="utf-8") as file:
        assert file.readline().startswith("source,method,")
