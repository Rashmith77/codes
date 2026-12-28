import csv
import json

import pytest

from src.polynomial.run_quadratic_analysis import run_quadratic_analysis
from src.polynomial.run_archive import verify_run_archive


def test_complete_quadratic_pipeline(tmp_path):
    result = run_quadratic_analysis(
        1.0, -5.0, 6.0,
        project_root=tmp_path,
        num_points=100,
    )

    analysis = result["analysis"]
    outputs = result["outputs"]

    assert analysis["classification"] == "Two distinct real roots"
    assert sorted(analysis["roots"]) == [2.0, 3.0]

    for path in outputs.values():
        assert path.is_file()
        assert path.stat().st_size > 0

    with outputs["json"].open(encoding="utf-8") as file:
        json_data = json.load(file)

    assert json_data["classification"] == analysis["classification"]

    with outputs["csv"].open(encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))

    # The quadratic exporter writes one summary row containing both roots.
    assert len(csv_rows) == 1
    assert float(csv_rows[0]["root_1_real"]) == 3.0
    assert float(csv_rows[0]["root_2_real"]) == 2.0
    assert float(csv_rows[0]["root_1_imaginary"]) == 0.0
    assert float(csv_rows[0]["root_2_imaginary"]) == 0.0
    assert float(csv_rows[0]["residual_1"]) == 0.0
    assert float(csv_rows[0]["residual_2"]) == 0.0

    report = outputs["report"].read_text(encoding="utf-8")
    assert "Quadratic Equation Analysis Report" in report
    assert "data:image/png;base64," in report
    assert "../html/quadratic_plot.html" in report

    assert result["integrity"]["overall_status"] == "verified"


@pytest.mark.parametrize(
    "value",
    [True, False, 1.5, "100"],
)
def test_pipeline_rejects_invalid_num_points(tmp_path, value):
    with pytest.raises(TypeError):
        run_quadratic_analysis(
            1, -5, 6,
            project_root=tmp_path,
            num_points=value,
        )


def test_pipeline_rejects_too_small_num_points(tmp_path):
    with pytest.raises(ValueError):
        run_quadratic_analysis(
            1, -5, 6,
            project_root=tmp_path,
            num_points=1,
        )


def test_pipeline_preserves_failed_run(tmp_path):
    with pytest.raises(ValueError):
        run_quadratic_analysis(
            0, 2, 3,
            project_root=tmp_path,
            num_points=100,
        )

    archive_root = tmp_path / "data" / "raw" / "polynomial_runs"
    archives = list(archive_root.iterdir())

    assert len(archives) == 1

    metadata_path = archives[0] / "execution_metadata.json"

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["status"] == "failed"
    assert metadata["error"]["type"] == "ValueError"


def test_pipeline_accepts_numpy_integer_num_points(tmp_path):
    import numpy as np

    result = run_quadratic_analysis(
        1, -5, 6,
        project_root=tmp_path,
        num_points=np.int64(100),
    )

    assert result["outputs"]["png"].is_file()


def test_consecutive_runs_have_independent_outputs(tmp_path):
    first = run_quadratic_analysis(
        1, -5, 6, project_root=tmp_path, num_points=100
    )

    artifact_names = ("png", "interactive_html", "json", "csv", "report")

    original_contents = {
        name: first["outputs"][name].read_bytes()
        for name in artifact_names
    }

    second = run_quadratic_analysis(
        1, -5, 6, project_root=tmp_path, num_points=100
    )

    assert first["run_id"] != second["run_id"]
    assert first["archive_directory"] != second["archive_directory"]

    for name in artifact_names:
        assert first["outputs"][name] != second["outputs"][name]
        assert first["outputs"][name].read_bytes() == original_contents[name]
        assert second["outputs"][name].is_file()

    assert verify_run_archive(first["archive_directory"])["overall_status"] == "verified"
    assert verify_run_archive(second["archive_directory"])["overall_status"] == "verified"
