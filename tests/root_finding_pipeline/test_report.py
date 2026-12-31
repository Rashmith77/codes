from src.root_finding.comparison import compare_root_finding_methods
from src.root_finding_pipeline.reproducibility import (
    collect_environment_metadata,
)
from src.reporting.root_finding_report import (
    generate_root_finding_report,
)


def benchmark_function(x):
    return x**3 - x - 2


def test_scientific_report_contains_results_and_metadata(tmp_path):
    comparison = compare_root_finding_methods(
        f=benchmark_function,
        interval=(1.0, 2.0),
        fixed_point_g=lambda x: (x + 2) ** (1 / 3),
        newton_x0=1.5,
        derivative=lambda x: 3 * x**2 - 1,
        secant_x0=1.0,
        secant_x1=2.0,
        reference_root=1.5213797068045676,
    )

    metadata = collect_environment_metadata()
    metadata["experiment"] = {
        "equation": "f(x) = x^3 - x - 2",
        "interval": [1.0, 2.0],
        "reference_root": 1.5213797068045676,
    }

    output = tmp_path / "report.html"

    result = generate_root_finding_report(
        comparison,
        metadata,
        output,
    )

    assert result == output
    assert output.is_file()

    content = output.read_text(encoding="utf-8")

    assert "Numerical Root-Finding Analysis" in content
    assert "Bisection" in content
    assert "Regula Falsi" in content
    assert "Fixed-Point" in content
    assert "Newton-Raphson" in content
    assert "Secant" in content
    assert "absolute residual" in content.lower()
    assert "numpy" in content


def test_report_includes_available_visualizations(tmp_path):
    (tmp_path / "figures").mkdir()
    (tmp_path / "html").mkdir()

    (tmp_path / "figures" / "convergence.png").write_bytes(b"PNG")
    (tmp_path / "html" / "convergence.html").write_text(
        "<html></html>",
        encoding="utf-8",
    )

    output = generate_root_finding_report(
        {},
        {"packages": {}, "experiment": {}},
        tmp_path / "report.html",
    )

    content = output.read_text(encoding="utf-8")

    assert "figures/convergence.png" in content
    assert "html/convergence.html" in content
