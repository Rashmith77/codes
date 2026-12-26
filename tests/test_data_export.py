
"""
Tests for the quadratic data-export module.
"""

import csv
import json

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
