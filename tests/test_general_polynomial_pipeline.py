import csv
import json

from src.polynomial.run_polynomial_analysis import run_polynomial_analysis
from src.polynomial.run_archive import verify_run_archive


def test_complete_general_polynomial_pipeline(tmp_path):
    """Test the complete polynomial analysis pipeline."""

    coefficients = [1, -4, 5, -2]

    pipeline_result = run_polynomial_analysis(
        coefficients=coefficients,
        project_root=tmp_path,
        num_points=100,
    )

    analysis = pipeline_result["analysis"]
    outputs = pipeline_result["outputs"]

    # 1. Check mathematical results.
    assert analysis["degree"] == 3
    assert analysis["complete"] is True

    roots = analysis["rational_roots"]

    assert len(roots) == 2
    assert roots[0]["value"] == 1
    assert roots[0]["multiplicity"] == 2
    assert roots[1]["value"] == 2
    assert roots[1]["multiplicity"] == 1

    # 2. Check all generated files.
    for output_path in outputs.values():
        assert output_path.exists()
        assert output_path.is_file()
        assert output_path.stat().st_size > 0

    # 3. Check JSON export.
    with open(outputs["json"], "r", encoding="utf-8") as file:
        json_data = json.load(file)

    assert json_data["degree"] == 3
    assert json_data["complete"] is True
    assert len(json_data["rational_roots"]) == 2

    json_roots = json_data["rational_roots"]

    assert json_roots[0]["value"]["numerator"] == 1
    assert json_roots[0]["multiplicity"] == 2

    assert json_roots[1]["value"]["numerator"] == 2
    assert json_roots[1]["multiplicity"] == 1

    # 4. Check CSV export.
    with open(outputs["csv"], "r", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))

    assert len(csv_rows) == 2
    assert csv_rows[0]["root_exact"] == "1/1"
    assert csv_rows[0]["multiplicity"] == "2"
    assert csv_rows[1]["root_exact"] == "2/1"
    assert csv_rows[1]["multiplicity"] == "1"

    # 5. Check generated report.
    report_text = outputs["report"].read_text(encoding="utf-8")
    assert "General Polynomial Analysis Report" in report_text
    assert "data:image/png;base64," in report_text
    assert "../html/polynomial_plot.html" in report_text

    # 6. Check execution log.
    log_text = outputs["log"].read_text(encoding="utf-8")

    assert "Starting general polynomial analysis pipeline." in log_text
    assert "completed successfully" in log_text

import pytest


@pytest.mark.parametrize("invalid_num_points", [True, 1.5, "100", False])
def test_pipeline_rejects_non_integer_num_points(tmp_path, invalid_num_points):
    with pytest.raises(TypeError):
        run_polynomial_analysis(
            coefficients=[1, -3, 2],
            project_root=tmp_path,
            num_points=invalid_num_points,
        )


def test_pipeline_rejects_too_small_num_points(tmp_path):
    with pytest.raises(ValueError):
        run_polynomial_analysis(
            coefficients=[1, -3, 2],
            project_root=tmp_path,
            num_points=1,
        )


def test_pipeline_logs_analysis_failure(tmp_path):
    with pytest.raises(ValueError):
        run_polynomial_analysis(
            coefficients=[0, 1],
            project_root=tmp_path,
            num_points=100,
        )

    log_path = tmp_path / "logs" / "polynomial_analysis.log"
    assert log_path.is_file()

    log_text = log_path.read_text(encoding="utf-8")
    assert "Starting general polynomial analysis pipeline." in log_text
    assert "General polynomial analysis pipeline failed." in log_text



def test_pipeline_accepts_numpy_integer_num_points(tmp_path):
    """NumPy integer types should be accepted as plotting resolutions."""
    import numpy as np

    result = run_polynomial_analysis(
        coefficients=[1, -3, 2],
        project_root=tmp_path,
        num_points=np.int64(100),
    )

    assert result["analysis"]["degree"] == 2
    assert result["outputs"]["png"].is_file()


def test_successful_pipeline_creates_completed_archive(tmp_path):
    """A successful pipeline run must preserve its input and metadata."""

    pipeline_result = run_polynomial_analysis(
        coefficients=[1, -4, 5, -2],
        project_root=tmp_path,
        num_points=100,
    )

    archive_directory = pipeline_result["archive_directory"]
    outputs = pipeline_result["outputs"]

    assert archive_directory.is_dir()
    assert outputs["archive_input"].is_file()
    assert outputs["archive_metadata"].is_file()

    with outputs["archive_input"].open(encoding="utf-8") as file:
        input_data = json.load(file)

    with outputs["archive_metadata"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert input_data["coefficients"] == [1, -4, 5, -2]
    assert input_data["num_points"] == 100

    assert metadata["status"] == "completed"
    assert metadata["completed_at_utc"] is not None
    assert metadata["run_id"] == pipeline_result["run_id"]


def test_failed_pipeline_preserves_failed_archive(tmp_path):
    """A failed analysis must preserve its input and exception."""

    with pytest.raises(ValueError):
        run_polynomial_analysis(
            coefficients=[0, 1],
            project_root=tmp_path,
            num_points=100,
        )

    archive_root = tmp_path / "data" / "raw" / "polynomial_runs"
    archive_directories = list(archive_root.iterdir())

    assert len(archive_directories) == 1

    archive_directory = archive_directories[0]
    input_path = archive_directory / "input.json"
    metadata_path = archive_directory / "execution_metadata.json"

    assert input_path.is_file()
    assert metadata_path.is_file()

    with input_path.open(encoding="utf-8") as file:
        input_data = json.load(file)

    with metadata_path.open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert input_data["coefficients"] == [0, 1]
    assert metadata["status"] == "failed"
    assert metadata["error"]["type"] == "ValueError"
    assert metadata["completed_at_utc"] is not None


def test_consecutive_runs_preserve_independent_outputs(tmp_path):
    """
    Two executions must have separate outputs.

    The second execution must not modify the first execution's files,
    and both execution archives must pass checksum verification.
    """

    coefficients = [1, -4, 5, -2]

    # Execute the pipeline for the first time.
    first_run = run_polynomial_analysis(
        coefficients=coefficients,
        project_root=tmp_path,
        num_points=100,
    )

    first_run_id = first_run["run_id"]
    first_archive = first_run["archive_directory"]
    first_outputs = first_run["outputs"]

    artifact_names = (
        "png",
        "interactive_html",
        "json",
        "csv",
        "report",
    )

    # Preserve the original contents for comparison.
    original_contents = {
        name: first_outputs[name].read_bytes()
        for name in artifact_names
    }

    # Execute the pipeline a second time with identical input.
    second_run = run_polynomial_analysis(
        coefficients=coefficients,
        project_root=tmp_path,
        num_points=100,
    )

    second_run_id = second_run["run_id"]
    second_archive = second_run["archive_directory"]
    second_outputs = second_run["outputs"]

    # 1. Each execution must have a unique identity and directory.
    assert first_run_id != second_run_id
    assert first_archive != second_archive

    # 2. Each generated artifact must have a distinct path.
    for name in artifact_names:
        assert first_outputs[name] != second_outputs[name]

    # 3. The first execution's files must remain unchanged.
    for name in artifact_names:
        assert first_outputs[name].is_file()
        assert first_outputs[name].read_bytes() == original_contents[name]

    # 4. The second execution must also contain all artifacts.
    for name in artifact_names:
        assert second_outputs[name].is_file()
        assert second_outputs[name].stat().st_size > 0

    # 5. Both archives must independently pass integrity checks.
    first_integrity = verify_run_archive(first_archive)
    second_integrity = verify_run_archive(second_archive)

    assert first_integrity["overall_status"] == "verified"
    assert second_integrity["overall_status"] == "verified"

    # 6. Confirm that both archives preserve their own run IDs.
    assert first_integrity["run_id"] == first_run_id
    assert second_integrity["run_id"] == second_run_id
