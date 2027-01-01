"""HTML reporting for unified numerical robustness analysis."""

import base64
from dataclasses import asdict
from html import escape
import json
from pathlib import Path


PLOT_FILES = {
    "Success rate": "success_rate.png",
    "Function evaluations": "function_evaluations.png",
    "Average iterations": "average_iterations.png",
    "Worst-case root error": "worst_case_error.png",
}


def _format(value, digits=6):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _image_html(path, title):
    path = Path(path)
    if not path.exists():
        return (
            f"<p class='missing'>Plot unavailable: "
            f"{escape(path.name)}</p>"
        )

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"<figure><img src='data:image/png;base64,{encoded}' "
        f"alt='{escape(title)}'><figcaption>"
        f"{escape(title)}</figcaption></figure>"
    )


def export_robustness_html(runs, metrics, output_path):
    """Export a self-contained HTML report with embedded plots."""
    if not runs:
        raise ValueError("runs must not be empty")
    if not metrics:
        raise ValueError("metrics must not be empty")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = sum(len(run.method_results) for run in runs)
    passed = sum(
        result.passed
        for run in runs
        for result in run.method_results
    )
    failed = total - passed
    success_rate = 100 * passed / total if total else 0.0

    source_totals = {}
    for result in metrics:
        entry = source_totals.setdefault(
            result.source, {"passed": 0, "total": 0}
        )
        entry["passed"] += result.passed_count
        entry["total"] += result.benchmark_count

    summary_rows = []
    for item in metrics:
        summary_rows.append(
            "<tr>"
            f"<td>{escape(item.source)}</td>"
            f"<td>{escape(item.method)}</td>"
            f"<td>{item.passed_count}/{item.benchmark_count}</td>"
            f"<td>{item.success_rate:.1%}</td>"
            f"<td>{_format(item.average_iterations)}</td>"
            f"<td>{_format(item.average_function_evaluations)}</td>"
            f"<td>{_format(item.worst_absolute_error)}</td>"
            f"<td>{item.stagnation_count}</td>"
            f"<td>{item.iteration_limit_count}</td>"
            "</tr>"
        )

    failure_rows = []
    for run in runs:
        for result in run.method_results:
            if result.passed:
                continue
            failure_rows.append(
                "<tr>"
                f"<td>{escape(run.benchmark_id)}</td>"
                f"<td>{escape(result.method)}</td>"
                f"<td>{escape(result.status)}</td>"
                f"<td>{_format(result.absolute_error)}</td>"
                f"<td>{escape(result.error or '')}</td>"
                "</tr>"
            )

    benchmark_rows = []
    for run in runs:
        benchmark_rows.append(
            "<tr>"
            f"<td>{escape(run.benchmark_id)}</td>"
            f"<td>{escape(run.benchmark_name)}</td>"
            f"<td>{escape(run.stress_category)}</td>"
            f"<td>{sum(r.passed for r in run.method_results)}"
            f"/{len(run.method_results)}</td>"
            f"<td>{'Yes' if run.all_passed else 'No'}</td>"
            "</tr>"
        )

    plots = "".join(
        _image_html(output_path.parent / filename, title)
        for title, filename in PLOT_FILES.items()
    )

    source_rows = "".join(
        "<tr>"
        f"<td>{escape(source)}</td>"
        f"<td>{data['passed']}/{data['total']}</td>"
        f"<td>{data['passed'] / data['total']:.1%}</td>"
        "</tr>"
        for source, data in sorted(source_totals.items())
        if data["total"]
    )

    report_data = {
        "benchmark_count": len(runs),
        "experiment_count": total,
        "passed_count": passed,
        "failed_count": failed,
        "success_rate": success_rate,
        "metrics": [asdict(item) for item in metrics],
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Numerical Robustness Analysis</title>
<style>
body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    max-width: 1250px;
    margin: 0 auto;
    padding: 28px;
    color: #20242a;
    line-height: 1.55;
}}
h1, h2 {{ color: #18334d; }}
section {{ margin: 38px 0; }}
.cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 14px;
}}
.card {{
    border: 1px solid #d9e0e7;
    border-radius: 8px;
    padding: 16px;
}}
.card strong {{ display: block; font-size: 1.6em; }}
table {{
    border-collapse: collapse;
    width: 100%;
    font-size: 0.9em;
    margin: 14px 0;
}}
th, td {{
    border: 1px solid #d9e0e7;
    padding: 9px;
    text-align: left;
}}
th {{ background: #edf2f6; }}
figure {{ margin: 24px 0; }}
img {{ max-width: 100%; height: auto; border: 1px solid #e0e0e0; }}
figcaption {{ color: #555; font-size: 0.9em; }}
.note, .missing {{ color: #555; }}
footer {{ border-top: 1px solid #ddd; margin-top: 40px; padding-top: 16px; }}
@media print {{
    body {{ max-width: none; }}
    section {{ break-inside: avoid; }}
}}
</style>
</head>
<body>
<h1>Numerical Robustness Analysis</h1>
<p>
Unified evaluation of project implementations and SciPy/reference
implementations across eight numerical stress benchmarks.
</p>

<section>
<h2>Executive Summary</h2>
<div class="cards">
<div class="card">Benchmarks<strong>{len(runs)}</strong></div>
<div class="card">Experiments<strong>{total}</strong></div>
<div class="card">Passed<strong>{passed}</strong></div>
<div class="card">Failed<strong>{failed}</strong></div>
<div class="card">Overall success<strong>{success_rate:.2f}%</strong></div>
</div>
</section>

<section>
<h2>Methodology</h2>
<p>
Each benchmark targets a numerical stress characteristic, including
multiple roots, shallow slopes, rapid exponential growth, close roots,
large and small scales, and oscillatory behaviour. Seven methods are
evaluated for each benchmark in both implementation groups.
</p>
<p>
A result passes only when the solver reports convergence and its root
error and normalized residual satisfy the configured validation
tolerances. Normalized residuals scale the residual by the maximum
absolute function value at the benchmark interval endpoints.
</p>
<p class="note">
Bracketing methods require a valid sign-changing interval. The
Regula Falsi reference is an independently coded reference
implementation because SciPy does not provide a built-in classic
Regula Falsi solver. SciPy's fixed-point interface does not expose
iteration counts, so those values are reported as unavailable.
Function evaluation counts for its mapping are measured separately.
</p>
</section>

<section>
<h2>Implementation Group Comparison</h2>
<table>
<thead><tr><th>Source</th><th>Passed</th><th>Success rate</th></tr></thead>
<tbody>{source_rows}</tbody>
</table>
</section>

<section>
<h2>Robustness Metrics by Method</h2>
<table>
<thead>
<tr>
<th>Source</th><th>Method</th><th>Passed</th><th>Success</th>
<th>Avg. iterations</th><th>Avg. function evaluations</th>
<th>Worst root error</th><th>Stagnations</th><th>Iteration limits</th>
</tr>
</thead>
<tbody>{''.join(summary_rows)}</tbody>
</table>
</section>

<section>
<h2>Benchmark Coverage</h2>
<table>
<thead>
<tr><th>ID</th><th>Benchmark</th><th>Stress category</th>
<th>Passed methods</th><th>All passed</th></tr>
</thead>
<tbody>{''.join(benchmark_rows)}</tbody>
</table>
</section>

<section>
<h2>Failure Analysis</h2>
<p>
Failures are retained in the results rather than hidden. A solver
may produce a numerically accurate root but still fail its native
convergence condition, for example when floating-point stagnation
prevents the solver from declaring convergence.
</p>
<table>
<thead>
<tr><th>Benchmark</th><th>Method</th><th>Status</th>
<th>Absolute error</th><th>Execution error</th></tr>
</thead>
<tbody>
{''.join(failure_rows) if failure_rows else '<tr><td colspan="5">No failures recorded.</td></tr>'}
</tbody>
</table>
</section>

<section>
<h2>Robustness Visualizations</h2>
{plots}
</section>

<section>
<h2>Interpretation and Limitations</h2>
<ul>
<li>Success rate measures the fraction of benchmark cases passed.</li>
<li>Average iteration counts exclude methods whose iteration counts
are unavailable.</li>
<li>Worst-case root error describes observed accuracy across this
benchmark set; it is not a formal condition number.</li>
<li>Evaluation and iteration comparisons depend on solver
implementations and stopping criteria.</li>
<li>These stress cases are controlled experiments, not an exhaustive
proof of numerical reliability for all functions.</li>
</ul>
</section>

<footer>
<p>Generated by the Mathematical Computing Lab robustness analysis.</p>
</footer>
</body>
</html>
"""

    output_path.write_text(html, encoding="utf-8")

    data_path = output_path.with_suffix(".json")
    data_path.write_text(
        json.dumps(report_data, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    return output_path
