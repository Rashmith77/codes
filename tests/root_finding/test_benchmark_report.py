"""Tests for integrated scientific benchmark HTML reports."""

from dataclasses import replace
from pathlib import Path

import pytest

from src.root_finding.scientific_validation import (
    run_all_benchmarks,
    generate_benchmark_html_report,
)


@pytest.fixture
def benchmark_runs():
    return run_all_benchmarks()


@pytest.fixture
def chart_directory(tmp_path):
    figures = tmp_path / "figures"
    figures.mkdir()

    names = (
        "benchmark_iterations",
        "benchmark_evaluations",
        "benchmark_accuracy",
        "benchmark_efficiency",
        "benchmark_convergence",
    )

    for name in names:
        (figures / f"{name}.png").write_bytes(b"test-png-content")
        (figures / f"{name}.html").write_text(
            "<html>Interactive chart</html>",
            encoding="utf-8",
        )

    return figures


def test_report_generates_html(
    benchmark_runs,
    chart_directory,
    tmp_path,
):
    output = tmp_path / "report.html"

    result = generate_benchmark_html_report(
        benchmark_runs,
        output,
        chart_directory,
    )

    assert result == output
    assert result.exists()

    content = result.read_text(encoding="utf-8")

    assert "Scientific Root-Finding Benchmark Report" in content
    assert "Benchmark methodology and results" in content
    assert "Efficiency comparison" in content
    assert content.count("data:image/png;base64,") == 5
    assert content.count("Open interactive chart") == 5


def test_report_uses_correct_relative_chart_links(
    benchmark_runs,
    chart_directory,
    tmp_path,
):
    output = tmp_path / "report.html"

    generate_benchmark_html_report(
        benchmark_runs,
        output,
        chart_directory,
    )

    content = output.read_text(encoding="utf-8")

    assert 'href="figures/benchmark_iterations.html"' in content
    assert 'href="figures/benchmark_convergence.html"' in content


def test_report_handles_missing_charts(
    benchmark_runs,
    tmp_path,
):
    figures = tmp_path / "empty_figures"
    figures.mkdir()

    output = tmp_path / "report.html"

    generate_benchmark_html_report(
        benchmark_runs,
        output,
        figures,
    )

    content = output.read_text(encoding="utf-8")

    assert "Figure unavailable" in content
    assert "Interactive chart unavailable" in content


def test_report_rejects_empty_runs(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        generate_benchmark_html_report([], tmp_path / "report.html")


def test_report_rejects_invalid_runs(tmp_path):
    with pytest.raises(TypeError, match="BenchmarkRun-like"):
        generate_benchmark_html_report(
            [object()],
            tmp_path / "report.html",
        )


def test_report_escapes_html_content(
    benchmark_runs,
    chart_directory,
    tmp_path,
):
    modified_runs = (
        replace(
            benchmark_runs[0],
            benchmark_name="<script>alert('test')</script>",
        ),
        *benchmark_runs[1:],
    )

    output = tmp_path / "report.html"

    generate_benchmark_html_report(
        modified_runs,
        output,
        chart_directory,
    )

    content = output.read_text(encoding="utf-8")

    assert "<script>alert('test')</script>" not in content
    assert "&lt;script&gt;" in content
