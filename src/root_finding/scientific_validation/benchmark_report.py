"""Generate an integrated HTML report for scientific benchmarks."""

import base64
import html
import os
from pathlib import Path

from .benchmark_reporting import (
    _validate_runs,
    analyze_benchmark_efficiency,
)


CHART_FILES = (
    ("Iterations", "benchmark_iterations.png", "benchmark_iterations.html"),
    ("Function evaluations", "benchmark_evaluations.png", "benchmark_evaluations.html"),
    ("Accuracy", "benchmark_accuracy.png", "benchmark_accuracy.html"),
    ("Efficiency", "benchmark_efficiency.png", "benchmark_efficiency.html"),
    ("Convergence", "benchmark_convergence.png", "benchmark_convergence.html"),
)


def _safe(value):
    """Convert a value to HTML-safe text."""
    return html.escape(str(value))


def _format_number(value):
    """Format numeric report values consistently."""
    if value is None:
        return "N/A"

    if isinstance(value, float):
        return f"{value:.8g}"

    return str(value)


def _image_html(path, title):
    """Embed an image as base64, or show a missing-file message."""
    if not path.is_file():
        return f'<p class="missing">Figure unavailable: {_safe(path.name)}</p>'

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")

    return (
        f'<img src="data:image/png;base64,{encoded}" '
        f'alt="{_safe(title)}" loading="lazy">'
    )


def generate_benchmark_html_report(
    benchmark_runs,
    output_path="results/scientific_validation/benchmark_report.html",
    figure_dir=None,
):
    """Generate an HTML report containing benchmark results and charts.

    PNG figures are embedded directly. Interactive Plotly charts are linked
    as separate HTML files in the figure directory.
    """

    runs = _validate_runs(benchmark_runs)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    figures = (
        Path(figure_dir)
        if figure_dir is not None
        else destination.parent / "figures"
    )

    efficiencies = analyze_benchmark_efficiency(runs)

    total_methods = sum(len(run.method_results) for run in runs)
    passing_methods = sum(
        1
        for run in runs
        for result in run.method_results
        if result.passed
    )

    passing_benchmarks = sum(1 for run in runs if run.all_passed)

    sections = []

    for run in runs:
        rows = []

        for result in run.method_results:
            status_class = "pass" if result.passed else "fail"
            status_text = "PASS" if result.passed else "FAIL"

            rows.append(
                "<tr>"
                f"<td>{_safe(result.method)}</td>"
                f"<td>{_format_number(result.root)}</td>"
                f"<td>{_format_number(result.absolute_error)}</td>"
                f"<td>{_format_number(result.absolute_residual)}</td>"
                f"<td>{_format_number(result.iterations)}</td>"
                f"<td>{_format_number(result.function_evaluations)}</td>"
                f'<td class="{status_class}">{status_text}</td>'
                "</tr>"
            )

        benchmark_status = "PASS" if run.all_passed else "FAIL"
        benchmark_class = "pass" if run.all_passed else "fail"

        sections.append(
            f"""
            <section class="benchmark">
                <h3>{_safe(run.benchmark_name)}</h3>
                <p>
                    <strong>Benchmark ID:</strong> {_safe(run.benchmark_id)}
                    &nbsp; | &nbsp;
                    <strong>Reference root:</strong>
                    {_format_number(run.reference_root)}
                    &nbsp; | &nbsp;
                    <strong>Status:</strong>
                    <span class="{benchmark_class}">{benchmark_status}</span>
                </p>
                <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Method</th>
                            <th>Approximate root</th>
                            <th>Absolute error</th>
                            <th>Absolute residual</th>
                            <th>Iterations</th>
                            <th>Function evaluations</th>
                            <th>Validation</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join(rows)}
                    </tbody>
                </table>
                </div>
            </section>
            """
        )

    efficiency_rows = []

    for item in efficiencies:
        efficiency_rows.append(
            "<tr>"
            f"<td>{_safe(item.benchmark_name)}</td>"
            f"<td>{_safe(item.best_method or 'None')}</td>"
            f"<td>{_format_number(item.function_evaluations)}</td>"
            f"<td>{_format_number(item.iterations)}</td>"
            f"<td>{item.passing_methods}/{item.total_methods}</td>"
            "</tr>"
        )

    chart_sections = []

    for title, png_name, html_name in CHART_FILES:
        png_path = figures / png_name
        html_path = figures / html_name

        image = _image_html(png_path, title)

        if html_path.is_file():
            relative_html_path = Path(
                os.path.relpath(html_path, destination.parent)
            ).as_posix()

            interactive_link = (
                f'<a href="{_safe(relative_html_path)}" target="_blank" '
                'rel="noopener noreferrer">Open interactive chart</a>'
            )
        else:
            interactive_link = '<span class="missing">Interactive chart unavailable</span>'

        chart_sections.append(
            f"""
            <section class="chart">
                <h3>{_safe(title)}</h3>
                {image}
                <p>{interactive_link}</p>
            </section>
            """
        )

    html_document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Scientific Root-Finding Benchmark Report</title>
<style>
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
                     sans-serif;
        max-width: 1200px;
        margin: 0 auto;
        padding: 28px;
        color: #20242a;
        background: #f7f8fa;
        line-height: 1.55;
    }}
    h1, h2, h3 {{ color: #182b49; }}
    h1 {{ margin-bottom: 6px; }}
    .subtitle {{ color: #5b6573; margin-top: 0; }}
    .summary {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 14px;
        margin: 24px 0;
    }}
    .metric, .benchmark, .chart {{
        background: white;
        border: 1px solid #dfe4eb;
        border-radius: 9px;
        padding: 18px;
        margin-bottom: 18px;
    }}
    .metric strong {{
        display: block;
        font-size: 1.7rem;
        color: #182b49;
    }}
    .metric span {{ color: #657184; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{
        border-collapse: collapse;
        width: 100%;
        font-size: 0.9rem;
    }}
    th, td {{
        border-bottom: 1px solid #e5e9ef;
        padding: 9px;
        text-align: left;
        white-space: nowrap;
    }}
    th {{ background: #f0f3f7; }}
    .pass {{ color: #167447; font-weight: 700; }}
    .fail {{ color: #b42318; font-weight: 700; }}
    .missing {{ color: #7a6470; font-style: italic; }}
    .chart img {{
        display: block;
        width: 100%;
        height: auto;
        border: 1px solid #e5e9ef;
        border-radius: 5px;
    }}
    a {{ color: #175cd3; }}
    footer {{
        color: #667085;
        border-top: 1px solid #dfe4eb;
        margin-top: 32px;
        padding-top: 16px;
        font-size: 0.85rem;
    }}
    @media print {{
        body {{ background: white; padding: 0; }}
        .benchmark, .chart {{ break-inside: avoid; }}
    }}
</style>
</head>
<body>
<h1>Scientific Root-Finding Benchmark Report</h1>
<p class="subtitle">
    Comparative numerical performance, accuracy, and validation results.
</p>

<div class="summary">
    <div class="metric">
        <strong>{len(runs)}</strong>
        <span>Benchmarks evaluated</span>
    </div>
    <div class="metric">
        <strong>{total_methods}</strong>
        <span>Method executions</span>
    </div>
    <div class="metric">
        <strong>{passing_methods}/{total_methods}</strong>
        <span>Passing method executions</span>
    </div>
    <div class="metric">
        <strong>{passing_benchmarks}/{len(runs)}</strong>
        <span>Benchmarks with all methods passing</span>
    </div>
</div>

<h2>Benchmark methodology and results</h2>
<p>
    Each numerical method is evaluated against the benchmark's reference
    root. Root error and the residual of the original function are reported
    separately. A method's validation status follows the benchmark runner's
    pass/fail criteria.
</p>

{''.join(sections)}

<h2>Efficiency comparison</h2>
<p>
    Passing methods are ranked by function evaluations, then iterations.
    These rankings apply to the configurations used in this benchmark run;
    they are not universal rankings of the algorithms.
</p>
<div class="benchmark table-wrap">
<table>
    <thead>
        <tr>
            <th>Benchmark</th>
            <th>Most efficient passing method</th>
            <th>Function evaluations</th>
            <th>Iterations</th>
            <th>Passing methods</th>
        </tr>
    </thead>
    <tbody>
        {''.join(efficiency_rows)}
    </tbody>
</table>
</div>

<h2>Benchmark visualizations</h2>
{''.join(chart_sections)}

<footer>
    Generated by the mathematical-computing-lab scientific validation
    reporting module.
</footer>
</body>
</html>
"""

    destination.write_text(html_document, encoding="utf-8")
    return destination
