"""Tests for the general polynomial HTML report generator."""

import pytest

from src.polynomial.polynomial_analysis import analyze_polynomial
from src.reporting.general_polynomial_report import (
    generate_general_polynomial_report,
)


def create_test_files(tmp_path):
    """Create temporary visualization files."""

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


def test_general_report_generation(tmp_path):
    """Test report generation and important report sections."""

    png, interactive, report = create_test_files(tmp_path)

    result = analyze_polynomial([1, -6, 11, -6])

    generated = generate_general_polynomial_report(
        result, png, interactive, report
    )

    assert generated.exists()

    content = generated.read_text(encoding="utf-8")

    assert "General Polynomial Analysis Report" in content
    assert "Rational Root Analysis" in content
    assert "Multiplicity" in content
    assert "Numerical Verification" in content
    assert "Remaining Polynomial" in content
    assert "Algorithm Scope and Limitations" in content
    assert "data:image/png;base64," in content
    assert 'href="../html/interactive.html"' in content


def test_report_with_repeated_roots(tmp_path):
    """Test that repeated-root multiplicities appear in the report."""

    png, interactive, report = create_test_files(tmp_path)

    result = analyze_polynomial([1, -4, 5, -2])

    generate_general_polynomial_report(
        result, png, interactive, report
    )

    content = report.read_text(encoding="utf-8")

    assert "<td>1</td>" in content
    assert "<td>2</td>" in content


def test_report_without_rational_roots(tmp_path):
    """Test reporting when no rational roots are discovered."""

    png, interactive, report = create_test_files(tmp_path)

    result = analyze_polynomial([1, 0, 1])

    generate_general_polynomial_report(
        result, png, interactive, report
    )

    content = report.read_text(encoding="utf-8")

    assert "No rational roots discovered" in content


def test_report_rejects_missing_png(tmp_path):
    """A missing PNG must raise FileNotFoundError."""

    interactive = tmp_path / "interactive.html"
    interactive.write_text("test", encoding="utf-8")

    result = analyze_polynomial([1, -3, 2])

    with pytest.raises(FileNotFoundError):
        generate_general_polynomial_report(
            result,
            tmp_path / "missing.png",
            interactive,
            tmp_path / "report.html",
        )


def test_report_rejects_missing_interactive_plot(tmp_path):
    """A missing interactive plot must raise FileNotFoundError."""

    png = tmp_path / "plot.png"
    png.write_bytes(b"test image")

    result = analyze_polynomial([1, -3, 2])

    with pytest.raises(FileNotFoundError):
        generate_general_polynomial_report(
            result,
            png,
            tmp_path / "missing.html",
            tmp_path / "report.html",
        )


def test_report_rejects_invalid_result():
    """A non-dictionary result must be rejected."""

    with pytest.raises(TypeError):
        generate_general_polynomial_report(
            [],
            "plot.png",
            "interactive.html",
            "report.html",
        )


def test_report_rejects_missing_result_fields(tmp_path):
    """Missing result fields must be rejected."""

    with pytest.raises(ValueError):
        generate_general_polynomial_report(
            {},
            tmp_path / "plot.png",
            tmp_path / "interactive.html",
            tmp_path / "report.html",
        )


def test_report_rejects_mismatched_verification(tmp_path):
    """Root and verification lists must have matching lengths."""

    png, interactive, report = create_test_files(tmp_path)

    result = analyze_polynomial([1, -3, 2])
    result["verification"] = []

    with pytest.raises(ValueError):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


def test_report_rejects_mismatched_verification_root(tmp_path):
    """Verification must refer to the corresponding exact root."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])

    result["verification"][0]["root"] = result["rational_roots"][1]["value"]

    with pytest.raises(ValueError, match="root"):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


def test_report_rejects_mismatched_verification_multiplicity(tmp_path):
    """Verification multiplicity must match the rational-root entry."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -4, 5, -2])

    result["verification"][0]["multiplicity"] += 1

    with pytest.raises(ValueError, match="multiplicity"):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


def test_report_rejects_inconsistent_degree(tmp_path):
    """Reported degree must agree with the coefficient array."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])

    result["degree"] += 1

    with pytest.raises(ValueError, match="degree"):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


@pytest.mark.parametrize("invalid_residual", [
    float("nan"),
    float("inf"),
    float("-inf"),
    -1.0,
    True,
])
def test_report_rejects_invalid_residual(tmp_path, invalid_residual):
    """Residuals must be finite and non-negative real numbers."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])

    result["verification"][0]["absolute_residual"] = invalid_residual

    with pytest.raises(ValueError):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


def test_report_rejects_invalid_multiplicity(tmp_path):
    """Boolean multiplicities must not be accepted as integers."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])

    result["rational_roots"][0]["multiplicity"] = True

    with pytest.raises(ValueError):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


def test_report_displays_exact_repeated_factorization(tmp_path):
    """The report must display exact factors and repeated multiplicity."""
    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -4, 5, -2])

    generate_general_polynomial_report(result, png, interactive, report)
    content = report.read_text(encoding="utf-8")

    assert "Exact Factorization and Reconstruction" in content
    assert "(x - 1)^2" in content
    assert "(x - 2)" in content
    assert "Verified:" in content
    assert "Reconstructed polynomial: x^3 - 4x^2 + 5x - 2" in content


def test_report_displays_fractional_factorization(tmp_path):
    """Fractional rational roots must remain exact in the report."""
    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([2, -1])

    generate_general_polynomial_report(result, png, interactive, report)
    content = report.read_text(encoding="utf-8")

    assert "(x - 1/2)" in content
    assert "(2)" in content
    assert "Verified:" in content


def test_report_preserves_unresolved_factor(tmp_path):
    """An unresolved polynomial factor must be shown explicitly."""
    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, 0, -2, 0])

    generate_general_polynomial_report(result, png, interactive, report)
    content = report.read_text(encoding="utf-8")

    assert "x × (x^2 - 2)" in content
    assert "A nonconstant polynomial factor remains" in content
    assert "Verified:" in content


def test_report_rejects_inconsistent_reconstruction_status(tmp_path):
    """The report must reject a false reconstruction verification flag."""
    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])
    result["reconstruction"]["verified"] = False

    with pytest.raises(ValueError, match="inconsistent"):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


@pytest.mark.parametrize("invalid_residual", [
    float("nan"),
    float("inf"),
    float("-inf"),
    -1.0,
    True,
    1.1,
])
def test_report_rejects_invalid_normalized_residual(
    tmp_path, invalid_residual
):
    """Normalized residuals must be finite and between zero and one."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])

    result["verification"][0]["normalized_residual"] = invalid_residual

    with pytest.raises(ValueError):
        generate_general_polynomial_report(
            result, png, interactive, report
        )


def test_report_displays_normalized_residual(tmp_path):
    """The HTML report displays normalized residual values."""

    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -3, 2])

    generate_general_polynomial_report(result, png, interactive, report)
    content = report.read_text(encoding="utf-8")

    assert "Normalized residual" in content


def test_report_displays_root_classification_summary(tmp_path):
    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial([1, -4, 5, -2])

    generate_general_polynomial_report(
        result, png, interactive, report
    )

    content = report.read_text(encoding="utf-8")

    assert "Root Classification and Multiplicity Summary" in content
    assert "Distinct rational roots" in content
    assert "Total rational root multiplicity" in content
    assert "Repeated rational roots" in content
    assert "Unresolved factor remains" in content
    assert "Rational-root extraction" in content


@pytest.mark.parametrize(
    ("field", "invalid_value", "coefficients"),
    [
        ("distinct_rational_root_count", 99, [1, -4, 5, -2]),
        ("total_rational_root_multiplicity", 99, [1, -4, 5, -2]),
        ("has_repeated_rational_roots", False, [1, -4, 5, -2]),
        ("has_unresolved_factor", False, [1, 0, 1]),
    ],
)
def test_report_rejects_inconsistent_classification_summary(
    tmp_path, field, invalid_value, coefficients
):
    png, interactive, report = create_test_files(tmp_path)
    result = analyze_polynomial(coefficients)

    result[field] = invalid_value

    with pytest.raises(ValueError, match="summary"):
        generate_general_polynomial_report(
            result, png, interactive, report
        )
