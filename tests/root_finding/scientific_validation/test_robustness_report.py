from src.root_finding.scientific_validation.unified_robustness_comparison import (
    run_unified_robustness_comparison,
)
from src.root_finding.scientific_validation.unified_robustness_analysis import (
    analyze_unified_robustness,
)
from src.root_finding.scientific_validation.robustness_report import (
    export_robustness_html,
)


def test_report_creates_html_and_json(metrics_and_runs, tmp_path):
    runs, metrics = metrics_and_runs

    path = export_robustness_html(
        runs, metrics, tmp_path / "report.html"
    )

    assert path.exists()
    assert path.with_suffix(".json").exists()


def test_report_contains_benchmark_and_method_results(
    metrics_and_runs, tmp_path
):
    runs, metrics = metrics_and_runs

    path = export_robustness_html(
        runs, metrics, tmp_path / "report.html"
    )
    content = path.read_text(encoding="utf-8")

    assert "Numerical Robustness Analysis" in content
    assert "R01_multiple_root" in content
    assert "Regula Falsi" in content
    assert "SciPy/Reference" in content


def test_report_embeds_available_plots(metrics_and_runs, tmp_path):
    runs, metrics = metrics_and_runs

    for filename in (
        "success_rate.png",
        "function_evaluations.png",
        "average_iterations.png",
        "worst_case_error.png",
    ):
        (tmp_path / filename).write_bytes(b"test image")

    path = export_robustness_html(
        runs, metrics, tmp_path / "report.html"
    )
    content = path.read_text(encoding="utf-8")

    assert "data:image/png;base64," in content


def test_report_rejects_empty_runs(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="runs must not be empty"):
        export_robustness_html(
            [], [], tmp_path / "report.html"
        )


import pytest


@pytest.fixture(scope="module")
def metrics_and_runs():
    runs = run_unified_robustness_comparison()
    metrics = analyze_unified_robustness(runs)
    return runs, metrics
