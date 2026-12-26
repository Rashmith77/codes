
"""
Module: html_report.py

Purpose:
    Generate a standalone HTML analysis report for a quadratic equation.

The report contains:
    - Equation coefficients and discriminant
    - Root classification and calculated roots
    - Absolute and normalized residuals
    - An embedded static PNG plot
    - A relative link to the interactive HTML plot
"""

import base64
import html
import os
from pathlib import Path


def generate_quadratic_report(
    result: dict,
    png_path: Path,
    interactive_html_path: Path,
    output_path: Path,
) -> Path:
    """
    Generate an HTML report from quadratic solver results.

    Parameters
    ----------
    result : dict
        Output dictionary returned by solve_quadratic().
    png_path : Path
        Path to the static PNG visualization.
    interactive_html_path : Path
        Path to the interactive HTML visualization.
    output_path : Path
        Destination path for the generated report.

    Returns
    -------
    Path
        Path to the generated HTML report.

    Raises
    ------
    ValueError
        If required result fields are missing.
    FileNotFoundError
        If either visualization file does not exist.
    """

    required_keys = {
        "coefficients",
        "discriminant",
        "classification",
        "roots",
        "residuals",
        "scaled_residuals",
    }

    missing_keys = required_keys.difference(result)

    if missing_keys:
        raise ValueError(
            f"Missing required result fields: {sorted(missing_keys)}"
        )

    png_path = Path(png_path)
    interactive_html_path = Path(interactive_html_path)
    output_path = Path(output_path)

    if not png_path.is_file():
        raise FileNotFoundError(
            f"PNG visualization not found: {png_path}"
        )

    if not interactive_html_path.is_file():
        raise FileNotFoundError(
            f"Interactive visualization not found: "
            f"{interactive_html_path}"
        )

    # Embed the PNG directly so the static image remains visible
    # even if the report is moved to another folder.
    image_data = base64.b64encode(
        png_path.read_bytes()
    ).decode("ascii")

    # Calculate the interactive plot path relative to the report.
    relative_interactive_path = os.path.relpath(
        interactive_html_path.resolve(),
        output_path.parent.resolve(),
    )

    interactive_link = html.escape(
        Path(relative_interactive_path).as_posix()
    )

    a, b, c = result["coefficients"]
    root_1, root_2 = result["roots"]

    def format_root(root):
        """Format real and complex roots for readable HTML output."""
        if isinstance(root, complex):
            return (
                f"{root.real:.12g} "
                f"{root.imag:+.12g}i"
            )

        return f"{root:.12g}"

    roots_html = (
        f"<li>{html.escape(format_root(root_1))}</li>"
        f"<li>{html.escape(format_root(root_2))}</li>"
    )

    residual_rows = ""

    for index, (absolute, scaled) in enumerate(
        zip(result["residuals"], result["scaled_residuals"]),
        start=1,
    ):
        residual_rows += (
            "<tr>"
            f"<td>Root {index}</td>"
            f"<td>{absolute:.6e}</td>"
            f"<td>{scaled:.6e}</td>"
            "</tr>"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Quadratic Equation Analysis Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1000px;
            margin: 40px auto;
            padding: 0 24px;
            line-height: 1.6;
            color: #222;
        }}
        h1, h2 {{ color: #17365d; }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ccc;
            padding: 10px;
            text-align: left;
        }}
        th {{ background: #edf2f7; }}
        .figure {{
            width: 100%;
            max-width: 850px;
            height: auto;
        }}
        .equation {{
            font-size: 1.2em;
            font-weight: bold;
        }}
    </style>
</head>
<body>

<h1>Quadratic Equation Analysis Report</h1>

<h2>1. Problem Definition</h2>
<p class="equation">
    {a}x² + ({b})x + ({c}) = 0
</p>

<h2>2. Discriminant and Classification</h2>
<p>Discriminant: {result["discriminant"]:.12g}</p>
<p>Classification: {html.escape(result["classification"])}</p>

<h2>3. Calculated Roots</h2>
<ul>
    {roots_html}
</ul>

<h2>4. Numerical Verification</h2>
<table>
    <tr>
        <th>Root</th>
        <th>Absolute residual</th>
        <th>Normalized residual</th>
    </tr>
    {residual_rows}
</table>

<h2>5. Static Visualization</h2>
<img
    class="figure"
    src="data:image/png;base64,{image_data}"
    alt="Quadratic polynomial plot"
>

<h2>6. Interactive Visualization</h2>
<p>
    <a href="{interactive_link}" target="_blank">
        Open interactive visualization
    </a>
</p>

<h2>7. Interpretation</h2>
<p>
    The solver classified the equation as
    <strong>{html.escape(result["classification"])}</strong>.
    The calculated roots were checked by evaluating the polynomial
    at each root. The residuals provide a numerical measure of
    how closely the calculated roots satisfy the original equation.
</p>

</body>
</html>
"""

    output_path.write_text(
        report_content,
        encoding="utf-8",
    )

    return output_path
