"""Tests for the quadratic HTML report generator."""

from src.polynomial.quadratic_solver import solve_quadratic
from src.reporting.html_report import generate_quadratic_report


def test_report_generation(tmp_path):
    """Test report content and relative interactive-plot link."""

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

    result = solve_quadratic(1, -5, 6)

    generated_path = generate_quadratic_report(
        result,
        png_path,
        interactive_path,
        report_path,
    )

    assert generated_path.exists()

    content = generated_path.read_text(encoding="utf-8")

    assert "Quadratic Equation Analysis Report" in content
    assert "Two distinct real roots" in content
    assert "Absolute residual" in content
    assert "Open interactive visualization" in content

    # The report is in reports/ and the plot is in html/.
    assert 'href="../html/interactive.html"' in content


def test_report_rejects_missing_png(tmp_path):
    """Verify that a missing PNG raises FileNotFoundError."""

    html_dir = tmp_path / "html"
    html_dir.mkdir()

    interactive_path = html_dir / "interactive.html"
    interactive_path.write_text("test", encoding="utf-8")

    result = solve_quadratic(1, -5, 6)

    import pytest

    with pytest.raises(FileNotFoundError):
        generate_quadratic_report(
            result,
            tmp_path / "missing.png",
            interactive_path,
            tmp_path / "report.html",
        )
