"""
Module: html_report.py

Purpose:
    Generate a standalone HTML analysis report for a quadratic equation.
"""

import base64
import html
import math
import os
import tempfile
from numbers import Real
from pathlib import Path


def _validate_result(result):
    """Validate the structure and numerical contents of solver results."""

    if not isinstance(result, dict):
        raise TypeError("result must be a dictionary.")

    required_keys = {
        "coefficients",
        "discriminant",
        "classification",
        "roots",
        "residuals",
        "scaled_residuals",
    }

    missing = required_keys.difference(result)

    if missing:
        raise ValueError(f"Missing required result fields: {sorted(missing)}")

    coefficients = result["coefficients"]

    if not isinstance(coefficients, (list, tuple)) or len(coefficients) != 3:
        raise ValueError("Coefficients must contain exactly three values.")

    for coefficient in coefficients:
        if (
            isinstance(coefficient, bool)
            or not isinstance(coefficient, Real)
            or not math.isfinite(coefficient)
        ):
            raise ValueError("Coefficients must be finite real numbers.")

    if coefficients[0] == 0:
        raise ValueError("The leading coefficient must not be zero.")

    discriminant = result["discriminant"]

    if (
        isinstance(discriminant, bool)
        or not isinstance(discriminant, Real)
        or math.isnan(discriminant)
    ):
        raise ValueError("Discriminant must be a real numerical value.")

    if not isinstance(result["classification"], str):
        raise ValueError("Classification must be a string.")

    roots = result["roots"]

    if not isinstance(roots, (list, tuple)) or len(roots) != 2:
        raise ValueError("Exactly two roots are required.")

    for root in roots:
        if isinstance(root, bool) or not isinstance(root, (Real, complex)):
            raise ValueError("Roots must be real or complex numerical values.")

        value = complex(root)

        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("Roots must have finite real and imaginary parts.")

    for field in ("residuals", "scaled_residuals"):
        values = result[field]

        if not isinstance(values, (list, tuple)) or len(values) != 2:
            raise ValueError(f"{field} must contain exactly two values.")

        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or math.isnan(value)
                or value < 0
            ):
                raise ValueError(
                    f"{field} must contain non-negative numerical values."
                )

    return coefficients, roots


def _format_root(root):
    """Format real and complex roots for readable HTML output."""

    value = complex(root)

    if value.imag == 0:
        return f"{value.real:.12g}"

    return f"{value.real:.12g} {value.imag:+.12g}i"


def generate_quadratic_report(
    result: dict,
    png_path: Path,
    interactive_html_path: Path,
    output_path: Path,
) -> Path:
    """
    Generate a validated HTML report from quadratic solver results.

    The PNG is embedded directly. The interactive visualization is
    linked using a relative path.
    """

    coefficients, roots = _validate_result(result)

    png_path = Path(png_path)
    interactive_html_path = Path(interactive_html_path)
    output_path = Path(output_path)

    if not png_path.is_file():
        raise FileNotFoundError(f"PNG visualization not found: {png_path}")

    if not interactive_html_path.is_file():
        raise FileNotFoundError(
            f"Interactive visualization not found: {interactive_html_path}"
        )

    image_data = base64.b64encode(
        png_path.read_bytes()
    ).decode("ascii")

    relative_path = os.path.relpath(
        interactive_html_path.resolve(),
        output_path.parent.resolve(),
    )

    interactive_link = html.escape(
        Path(relative_path).as_posix(),
        quote=True,
    )

    a, b, c = coefficients

    roots_html = "".join(
        f"<li>{html.escape(_format_root(root))}</li>"
        for root in roots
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

    classification = html.escape(result["classification"])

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
            overflow-wrap: anywhere;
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
<p>Classification: {classification}</p>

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
    <a href="{interactive_link}" target="_blank"
       rel="noopener noreferrer">
        Open interactive visualization
    </a>
</p>

<h2>7. Interpretation</h2>
<p>
    The solver classified the equation as
    <strong>{classification}</strong>.
    The calculated roots were checked by evaluating the polynomial
    at each root. The residuals provide a numerical measure of
    how closely the calculated roots satisfy the original equation.
</p>

</body>
</html>
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file first, then atomically replace the target.
    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(report_content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, output_path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return output_path
