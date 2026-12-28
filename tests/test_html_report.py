"""Tests for the quadratic HTML report generator."""

import pytest

from src.polynomial.quadratic_solver import solve_quadratic
from src.reporting.html_report import generate_quadratic_report


def create_report_inputs(tmp_path):
    figures_dir = tmp_path / "figures"
    html_dir = tmp_path / "html"
    reports_dir = tmp_path / "reports"

    figures_dir.mkdir()
    html_dir.mkdir()
    reports_dir.mkdir()

    png_path = figures_dir / "plot.png"
    interactive_path = html_dir / "interactive.html"
    report_path = reports_dir / "report.html"

    png_path.write_bytes(b"test image")
    interactive_path.write_text(
        "<html>Interactive plot</html>",
        encoding="utf-8",
    )

    return png_path, interactive_path, report_path


def test_report_generation(tmp_path):
    png_path, interactive_path, report_path = create_report_inputs(tmp_path)

    result = solve_quadratic(1, -5, 6)

    generated_path = generate_quadratic_report(
        result,
        png_path,
        interactive_path,
        report_path,
    )

    assert generated_path.is_file()

    content = generated_path.read_text(encoding="utf-8")

    assert "Quadratic Equation Analysis Report" in content
    assert "Two distinct real roots" in content
    assert "Absolute residual" in content
    assert "Open interactive visualization" in content
    assert 'href="../html/interactive.html"' in content
    assert 'rel="noopener noreferrer"' in content
    assert content.count("<tr>") == 3


def test_report_rejects_missing_png(tmp_path):
    _, interactive_path, report_path = create_report_inputs(tmp_path)

    result = solve_quadratic(1, -5, 6)

    with pytest.raises(FileNotFoundError):
        generate_quadratic_report(
            result,
            tmp_path / "missing.png",
            interactive_path,
            report_path,
        )


def test_report_rejects_missing_interactive_html(tmp_path):
    png_path, _, report_path = create_report_inputs(tmp_path)

    result = solve_quadratic(1, -5, 6)

    with pytest.raises(FileNotFoundError):
        generate_quadratic_report(
            result,
            png_path,
            tmp_path / "missing.html",
            report_path,
        )


def test_report_rejects_non_dictionary_result(tmp_path):
    png_path, interactive_path, report_path = create_report_inputs(tmp_path)

    with pytest.raises(TypeError):
        generate_quadratic_report(
            [],
            png_path,
            interactive_path,
            report_path,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("coefficients", (1, 2)),
        ("coefficients", (0, 2, 3)),
        ("roots", (1,)),
        ("roots", (1, float("inf"))),
        ("residuals", (0.0,)),
        ("scaled_residuals", (0.0,)),
        ("residuals", (0.0, float("nan"))),
        ("scaled_residuals", (-1.0, 0.0)),
        ("classification", 123),
        ("discriminant", float("nan")),
    ],
)
def test_report_rejects_malformed_result_fields(
    tmp_path, field, value
):
    png_path, interactive_path, report_path = create_report_inputs(tmp_path)

    result = solve_quadratic(1, -5, 6)
    result[field] = value

    with pytest.raises(ValueError):
        generate_quadratic_report(
            result,
            png_path,
            interactive_path,
            report_path,
        )


def test_report_escapes_classification_html(tmp_path):
    png_path, interactive_path, report_path = create_report_inputs(tmp_path)

    result = solve_quadratic(1, -5, 6)
    result["classification"] = '<script>alert("unsafe")</script>'

    generate_quadratic_report(
        result,
        png_path,
        interactive_path,
        report_path,
    )

    content = report_path.read_text(encoding="utf-8")

    assert "<script>alert(" not in content
    assert "&lt;script&gt;" in content
    assert "&lt;/script&gt;" in content


def test_report_rejects_mismatched_residual_lengths(tmp_path):
    png_path, interactive_path, report_path = create_report_inputs(tmp_path)

    result = solve_quadratic(1, -5, 6)
    result["scaled_residuals"] = (0.0,)

    with pytest.raises(ValueError, match="scaled_residuals"):
        generate_quadratic_report(
            result,
            png_path,
            interactive_path,
            report_path,
        )


def test_report_does_not_overwrite_existing_file_on_validation_error(tmp_path):
    png_path, interactive_path, report_path = create_report_inputs(tmp_path)

    original = "existing report content"
    report_path.write_text(original, encoding="utf-8")

    result = solve_quadratic(1, -5, 6)
    result["roots"] = (float("nan"), 2.0)

    with pytest.raises(ValueError):
        generate_quadratic_report(
            result,
            png_path,
            interactive_path,
            report_path,
        )

    assert report_path.read_text(encoding="utf-8") == original
