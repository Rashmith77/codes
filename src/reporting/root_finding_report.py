"""Generate a scientific HTML report for root-finding experiments."""

from html import escape
import json
from pathlib import Path


METHOD_DESCRIPTIONS = {
    "Bisection": (
        "Repeatedly halves a sign-changing interval. "
        "It is reliable when the initial interval brackets a root."
    ),
    "Regula Falsi": (
        "Uses a secant-line intersection while maintaining a "
        "sign-changing bracket."
    ),
    "Fixed-Point": (
        "Iterates x(n+1) = g(x(n)) until successive iterates satisfy "
        "the stopping criterion."
    ),
    "Newton-Raphson": (
        "Uses the derivative to construct successive tangent-line "
        "root estimates."
    ),
    "Secant": (
        "Approximates the derivative using two previous estimates "
        "and does not require an analytical derivative."
    ),
    "Brent": (
        "Combines bisection, secant interpolation and inverse "
        "quadratic interpolation while maintaining a bracketing interval."
    ),
    "Ridder": (
        "Uses an exponential interpolation formula with a bracketing "
        "strategy to obtain accurate root estimates."
    ),
}


def generate_root_finding_report(
    comparison,
    metadata,
    output_path,
):
    """Generate a self-contained HTML document with relative asset links."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    rows = []

    for name, item in comparison.items():
        rows.append(
            "<tr>"
            f"<td>{escape(name)}</td>"
            f"<td>{item.root:.14f}</td>"
            f"<td>{item.absolute_error:.4e}</td>"
            f"<td>{item.absolute_residual:.4e}</td>"
            f"<td>{item.iterations}</td>"
            f"<td>{item.function_evaluations}</td>"
            f"<td>{'Yes' if item.converged else 'No'}</td>"
            "</tr>"
        )

    method_sections = []

    for name in comparison:
        description = METHOD_DESCRIPTIONS.get(
            name,
            "Numerical root-finding method.",
        )

        method_sections.append(
            f"<li><strong>{escape(name)}:</strong> "
            f"{escape(description)}</li>"
        )

    figure_names = [
        ("Convergence history", "convergence.png"),
        ("Residual history", "residuals.png"),
        ("Method cost comparison", "method_comparison.png"),
        ("Root approximations", "root_approximations.png"),
    ]

    figures = []

    for title, filename in figure_names:
        relative_path = Path("figures") / filename

        if (destination.parent / relative_path).is_file():
            figures.append(
                f"""
                <figure>
                    <img src="{relative_path.as_posix()}"
                         alt="{escape(title)}">
                    <figcaption>{escape(title)}</figcaption>
                </figure>
                """
            )

    interactive_names = [
        "convergence.html",
        "residuals.html",
        "method_comparison.html",
        "root_approximations.html",
    ]

    interactive_links = []

    for filename in interactive_names:
        relative_path = Path("html") / filename

        if (destination.parent / relative_path).is_file():
            interactive_links.append(
                f'<li><a href="{relative_path.as_posix()}">'
                f'{escape(filename)}</a></li>'
            )

    metadata_json = escape(
        json.dumps(metadata, indent=2, allow_nan=False)
    )

    experiment = metadata.get("experiment", {})
    equation = escape(experiment.get("equation", "Not specified"))
    interval = escape(str(experiment.get("interval", "Not specified")))
    reference_root = experiment.get("reference_root", "Not specified")

    packages = metadata.get("packages", {})
    package_rows = "".join(
        f"<tr><td>{escape(name)}</td>"
        f"<td>{escape(str(package_version))}</td></tr>"
        for name, package_version in packages.items()
    )

    html_document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Numerical Root-Finding Analysis</title>
<style>
body {{
    font-family: Arial, sans-serif;
    max-width: 1100px;
    margin: 35px auto;
    padding: 0 22px;
    line-height: 1.65;
    color: #222;
}}
h1, h2 {{ color: #17365d; }}
table {{
    width: 100%;
    border-collapse: collapse;
    margin: 20px 0;
}}
th, td {{
    border: 1px solid #ccc;
    padding: 10px;
    text-align: left;
}}
th {{ background: #eaf0f7; }}
figure {{ margin: 28px 0; }}
figure img {{
    display: block;
    max-width: 100%;
    height: auto;
    border: 1px solid #ddd;
}}
figcaption {{ margin-top: 8px; font-weight: bold; }}
pre {{
    overflow-x: auto;
    padding: 16px;
    background: #f4f4f4;
    white-space: pre-wrap;
}}
.note {{
    background: #f1f5f9;
    padding: 15px;
    border-left: 4px solid #416b91;
}}
</style>
</head>
<body>

<h1>Numerical Root-Finding Analysis</h1>

<p>
Scientific comparison of seven numerical methods applied to a
nonlinear polynomial equation.
</p>

<h2>1. Mathematical Problem</h2>

<p>
The benchmark equation is:
</p>

<p><strong>{equation}</strong></p>

<p>
Initial bracketing interval: {interval}<br>
Reference root: {reference_root}
</p>

<h2>2. Numerical Methods</h2>
<ul>
{''.join(method_sections)}
</ul>

<h2>3. Experimental Results</h2>

<table>
<thead>
<tr>
<th>Method</th>
<th>Root</th>
<th>Absolute Error</th>
<th>Absolute Residual</th>
<th>Iterations</th>
<th>Function Evaluations</th>
<th>Converged</th>
</tr>
</thead>
<tbody>
{''.join(rows)}
</tbody>
</table>

<h2>4. Convergence and Residual Analysis</h2>

<p>
Absolute error measures the distance from the supplied reference root.
Absolute residual measures the magnitude of the original equation
evaluated at the computed root.
</p>

<p>
A small residual indicates that the computed value approximately
satisfies the equation. It does not, by itself, guarantee a small
root error for every possible problem.
</p>

<p class="note">
For fixed-point iteration, the solver's iteration error is based on
successive iterates. The comparison residual is independently
calculated using the original benchmark equation.
</p>

<h2>5. Visualizations</h2>
{''.join(figures)}

<h2>6. Interactive Visualizations</h2>
<ul>
{''.join(interactive_links)}
</ul>

<h2>7. Software Environment</h2>

<table>
<thead>
<tr><th>Package</th><th>Version</th></tr>
</thead>
<tbody>
{package_rows}
</tbody>
</table>

<h2>8. Complete Environment Metadata</h2>
<pre>{metadata_json}</pre>

<h2>9. Conclusion</h2>

<p>
All seven methods were evaluated using the same benchmark equation.
Their iteration counts, function evaluations, computed roots and
residuals provide a basis for comparing their performance under
this particular experimental configuration.
</p>

<p>
The observed performance should not be interpreted as a universal
ranking: convergence behavior depends on the equation, initial
estimates, tolerances and implementation.
</p>

<hr>
<p><small>
Generated by Mathematical Computing Laboratory — Module 04.
</small></p>

</body>
</html>
"""

    destination.write_text(html_document, encoding="utf-8")
    return destination
