"""
Module: general_polynomial_report.py

Purpose:
    Generate an HTML report for general polynomial analysis.

Includes:
    - Polynomial definition and degree.
    - Exact rational roots and multiplicities.
    - Numerical residual verification.
    - Remaining unresolved polynomial.
    - Embedded PNG visualization.
    - Relative link to interactive HTML visualization.
    - Algorithm scope and limitations.
"""

import base64
import html
import math
import os
from fractions import Fraction
from pathlib import Path
from numbers import Integral


def _format_number(value):
    """Format integers and exact rational numbers."""

    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)

        return f"{value.numerator}/{value.denominator}"

    return str(value)


def _format_polynomial(coefficients):
    """
    Format descending-order polynomial coefficients.

    Example:
        [1, -2, 0, 1] -> x^3 - 2x^2 + 1
    """

    degree = len(coefficients) - 1
    terms = []

    for index, coefficient in enumerate(coefficients):
        coefficient = Fraction(coefficient)

        if coefficient == 0:
            continue

        power = degree - index
        magnitude = abs(coefficient)

        if power == 0:
            term = _format_number(magnitude)
        elif power == 1:
            term = "x" if magnitude == 1 else (
                f"{_format_number(magnitude)}x"
            )
        else:
            term = "x" + f"^{power}" if magnitude == 1 else (
                f"{_format_number(magnitude)}x^{power}"
            )

        if not terms:
            terms.append(
                ("-" if coefficient < 0 else "") + term
            )
        else:
            sign = " - " if coefficient < 0 else " + "
            terms.append(sign + term)

    return "".join(terms) if terms else "0"


def _format_linear_factor(root):
    """Format an exact rational linear factor."""
    root = Fraction(root)

    if root == 0:
        return "x"

    if root > 0:
        return f"(x - {_format_number(root)})"

    return f"(x + {_format_number(abs(root))})"


def _format_factorization(factorization):
    """Build a readable exact factorization expression."""
    factors = []

    for item in factorization["linear_factors"]:
        factor = _format_linear_factor(item["root"])
        multiplicity = item["multiplicity"]

        if multiplicity > 1:
            factor += f"^{multiplicity}"

        factors.append(factor)

    remaining = _format_polynomial(
        factorization["remaining_factor"]
    )

    factors.append(f"({remaining})")
    return " × ".join(factors)

def generate_general_polynomial_report(
    result: dict,
    png_path: Path,
    interactive_html_path: Path,
    output_path: Path,
) -> Path:
    """
    Generate a general polynomial HTML analysis report.

    Parameters
    ----------
    result : dict
        Output returned by analyze_polynomial().
    png_path : Path
        Static PNG visualization.
    interactive_html_path : Path
        Interactive HTML visualization.
    output_path : Path
        Destination HTML report.

    Returns
    -------
    Path
        Path to the generated report.
    """

    if not isinstance(result, dict):
        raise TypeError("Result must be a dictionary.")

    required_keys = {
        "coefficients",
        "degree",
        "rational_roots",
        "verification",
        "remaining_polynomial_coefficients",
        "remaining_degree",
        "complete",
        "classification",
        "factorization",
        "reconstruction",
        "distinct_rational_root_count",
        "total_rational_root_multiplicity",
        "has_repeated_rational_roots",
        "has_unresolved_factor",
    }

    missing_keys = required_keys.difference(result)

    if missing_keys:
        raise ValueError(
            f"Missing required result fields: {sorted(missing_keys)}"
        )

    coefficients = result["coefficients"]
    roots = result["rational_roots"]
    verification = result["verification"]
    remaining = result["remaining_polynomial_coefficients"]

    if not isinstance(coefficients, list) or not coefficients:
        raise ValueError("Coefficients must be a non-empty list.")

    if not isinstance(roots, list):
        raise ValueError("Rational roots must be a list.")

    if not isinstance(verification, list):
        raise ValueError("Verification must be a list.")

    if not isinstance(remaining, list) or not remaining:
        raise ValueError("Remaining polynomial must be a non-empty list.")

    if len(roots) != len(verification):
        raise ValueError(
            "Root and verification entries must have matching lengths."
        )

    degree = result["degree"]
    remaining_degree = result["remaining_degree"]

    if (
        isinstance(degree, bool)
        or not isinstance(degree, Integral)
        or degree != len(coefficients) - 1
    ):
        raise ValueError(
            "Reported degree does not match the polynomial coefficients."
        )

    if (
        isinstance(remaining_degree, bool)
        or not isinstance(remaining_degree, Integral)
        or remaining_degree != len(remaining) - 1
    ):
        raise ValueError(
            "Reported remaining degree does not match the remaining polynomial."
        )

    if not isinstance(result["complete"], bool):
        raise ValueError("'complete' must be a boolean.")

    for root in roots:
        if not isinstance(root, dict):
            raise ValueError("Each root entry must be a dictionary.")

        if not {"value", "multiplicity"}.issubset(root):
            raise ValueError("Invalid rational-root entry.")

        if not isinstance(root["value"], Fraction):
            raise ValueError("Root values must be Fraction objects.")

        multiplicity = root["multiplicity"]

        if (
            isinstance(multiplicity, bool)
            or not isinstance(multiplicity, int)
            or multiplicity < 1
        ):
            raise ValueError("Multiplicity must be a positive integer.")


    # Validate root classification and multiplicity summaries.
    expected_distinct_count = len(roots)

    expected_total_multiplicity = sum(
        root["multiplicity"] for root in roots
    )

    expected_repeated_status = any(
        root["multiplicity"] > 1 for root in roots
    )

    expected_unresolved_status = remaining_degree > 0

    summary_fields = {
        "distinct_rational_root_count": expected_distinct_count,
        "total_rational_root_multiplicity": expected_total_multiplicity,
        "has_repeated_rational_roots": expected_repeated_status,
        "has_unresolved_factor": expected_unresolved_status,
    }

    for field, expected in summary_fields.items():
        if (
            result[field] != expected
            or type(result[field]) is not type(expected)
        ):
            raise ValueError(
                f"Invalid or inconsistent summary field: {field}"
            )

    if expected_total_multiplicity + remaining_degree != degree:
        raise ValueError(
            "Root multiplicities and remaining degree do not match "
            "the original polynomial degree."
        )

    if result["complete"] != (remaining_degree == 0):
        raise ValueError(
            "Completion status does not match the remaining polynomial degree."
        )

    for item in verification:
        if not isinstance(item, dict):
            raise ValueError("Each verification entry must be a dictionary.")

        if not {
            "root",
            "multiplicity",
            "absolute_residual",
            "normalized_residual",
        }.issubset(item):
            raise ValueError("Invalid verification entry.")

        residual = item["absolute_residual"]
        normalized_residual = item["normalized_residual"]

        for value in (residual, normalized_residual):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    "Residuals must be finite and non-negative."
                )

        if normalized_residual > 1.0:
            raise ValueError(
                "Normalized residual must not exceed 1."
            )

        multiplicity = item["multiplicity"]

        if (
            isinstance(multiplicity, bool)
            or not isinstance(multiplicity, Integral)
            or multiplicity < 1
        ):
            raise ValueError(
                "Verification multiplicity must be a positive integer."
            )

    # Ensure numerical verification corresponds to the exact roots.
    for root, item in zip(roots, verification):
        if root["value"] != item["root"]:
            raise ValueError(
                "Verification root does not match the corresponding rational root."
            )

        if int(root["multiplicity"]) != int(item["multiplicity"]):
            raise ValueError(
                "Verification multiplicity does not match the corresponding rational root."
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
            f"Interactive visualization not found: {interactive_html_path}"
        )

    # Embed the PNG so the report remains portable.
    image_data = base64.b64encode(
        png_path.read_bytes()
    ).decode("ascii")

    # Calculate a relative link to the interactive plot.
    relative_path = os.path.relpath(
        interactive_html_path.resolve(),
        output_path.parent.resolve(),
    )

    interactive_link = html.escape(
        Path(relative_path).as_posix(),
        quote=True,
    )

    polynomial = html.escape(
        _format_polynomial(coefficients)
    )

    # Build rational-root table.
    root_rows = ""

    for root in roots:
        root_value = html.escape(
            _format_number(root["value"])
        )

        root_rows += (
            "<tr>"
            f"<td>{root_value}</td>"
            f"<td>{root['multiplicity']}</td>"
            "</tr>"
        )

    if not root_rows:
        root_rows = (
            '<tr><td colspan="2">No rational roots discovered.</td></tr>'
        )

    # Build numerical verification table.
    verification_rows = ""

    for index, item in enumerate(verification, start=1):
        root_value = html.escape(
            _format_number(item["root"])
        )

        verification_rows += (
            "<tr>"
            f"<td>{index}</td>"
            f"<td>{root_value}</td>"
            f"<td>{item['multiplicity']}</td>"
            f"<td>{item['absolute_residual']:.6e}</td>"
            f"<td>{item['normalized_residual']:.6e}</td>"
            "</tr>"
        )

    if not verification_rows:
        verification_rows = (
            '<tr><td colspan="5">No roots available for verification.</td></tr>'
        )

    remaining_polynomial = html.escape(
        _format_polynomial(remaining)
    )

    classification = html.escape(
        str(result["classification"])
    )


    repeated_status = (
        "Yes" if result["has_repeated_rational_roots"] else "No"
    )

    unresolved_status = (
        "Yes" if result["has_unresolved_factor"] else "No"
    )

    extraction_status = (
        "Complete" if result["complete"] else "Partial"
    )


    factorization = result["factorization"]
    reconstruction = result["reconstruction"]

    if not isinstance(factorization, dict):
        raise ValueError("Factorization must be a dictionary.")

    if not {"linear_factors", "remaining_factor"}.issubset(factorization):
        raise ValueError("Invalid factorization structure.")

    if not isinstance(factorization["linear_factors"], list):
        raise ValueError("Linear factors must be a list.")

    if factorization["remaining_factor"] != remaining:
        raise ValueError(
            "Factorization remaining factor does not match the analysis result."
        )

    for factor in factorization["linear_factors"]:
        if not isinstance(factor, dict):
            raise ValueError("Each linear factor must be a dictionary.")

        if not {"root", "multiplicity"}.issubset(factor):
            raise ValueError("Invalid linear factor entry.")

        if not isinstance(factor["root"], Fraction):
            raise ValueError("Linear factor roots must be Fraction objects.")

        multiplicity = factor["multiplicity"]
        if (
            isinstance(multiplicity, bool)
            or not isinstance(multiplicity, Integral)
            or multiplicity < 1
        ):
            raise ValueError("Linear factor multiplicity must be positive.")

    if not isinstance(reconstruction, dict):
        raise ValueError("Reconstruction must be a dictionary.")

    if not {"reconstructed_coefficients", "verified"}.issubset(reconstruction):
        raise ValueError("Invalid reconstruction structure.")

    if not isinstance(reconstruction["verified"], bool):
        raise ValueError("Reconstruction verification must be a boolean.")

    reconstructed = reconstruction["reconstructed_coefficients"]

    if not isinstance(reconstructed, list) or not reconstructed:
        raise ValueError("Reconstructed coefficients must be a non-empty list.")

    if reconstruction["verified"] != (
        [Fraction(value) for value in reconstructed]
        == [Fraction(value) for value in coefficients]
    ):
        raise ValueError("Reconstruction verification status is inconsistent.")

    factorization_expression = html.escape(
        _format_factorization(factorization)
    )

    reconstructed_polynomial = html.escape(
        _format_polynomial(reconstructed)
    )

    reconstruction_status = (
        "Verified: reconstructed coefficients match the original polynomial."
        if reconstruction["verified"]
        else "Not verified: reconstructed coefficients do not match."
    )
    reconstruction_status = html.escape(reconstruction_status)

    if result["complete"]:
        completion_message = (
            "All nonconstant factors were extracted as rational "
            "linear factors."
        )
    else:
        completion_message = (
            "A nonconstant polynomial factor remains. It may contain "
            "irrational or complex roots."
        )

    completion_message = html.escape(completion_message)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>General Polynomial Analysis Report</title>

    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 1100px;
            margin: 40px auto;
            padding: 0 24px;
            line-height: 1.6;
            color: #222;
        }}

        h1, h2 {{
            color: #17365d;
        }}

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

        th {{
            background: #edf2f7;
        }}

        .figure {{
            width: 100%;
            max-width: 900px;
            height: auto;
        }}

        .equation {{
            font-size: 1.2em;
            font-weight: bold;
            overflow-wrap: anywhere;
        }}

        .notice {{
            background: #f3f5f8;
            padding: 15px;
            border-left: 4px solid #607d9b;
        }}
    </style>
</head>

<body>

<h1>General Polynomial Analysis Report</h1>

<h2>1. Problem Definition</h2>

<p class="equation">
    P(x) = {polynomial} = 0
</p>

<p>Polynomial degree: {result["degree"]}</p>

<h2>2. Rational Root Analysis</h2>

<p>Classification: {classification}</p>

<table>
    <tr>
        <th>Exact rational root</th>
        <th>Multiplicity</th>
    </tr>
    {root_rows}
</table>

<h3>Root Classification and Multiplicity Summary</h3>

<table>
    <tr>
        <th>Measure</th>
        <th>Result</th>
    </tr>
    <tr>
        <td>Distinct rational roots</td>
        <td>{result["distinct_rational_root_count"]}</td>
    </tr>
    <tr>
        <td>Total rational root multiplicity</td>
        <td>{result["total_rational_root_multiplicity"]}</td>
    </tr>
    <tr>
        <td>Repeated rational roots</td>
        <td>{repeated_status}</td>
    </tr>
    <tr>
        <td>Unresolved factor remains</td>
        <td>{unresolved_status}</td>
    </tr>
    <tr>
        <td>Rational-root extraction</td>
        <td>{extraction_status}</td>
    </tr>
</table>

<h2>3. Numerical Verification</h2>

<table>
    <tr>
        <th>Root index</th>
        <th>Root</th>
        <th>Multiplicity</th>
        <th>Absolute residual</th>
        <th>Normalized residual</th>
    </tr>
    {verification_rows}
</table>

<p>
    The absolute residual measures the magnitude of P(r) when the
    original polynomial is evaluated numerically at the discovered
    root r. The normalized residual scales this value by the sum of
    the absolute polynomial terms evaluated at r.
</p>

<h2>4. Remaining Polynomial</h2>

<p class="equation">
    Remaining factor: {remaining_polynomial}
</p>

<p>Remaining degree: {result["remaining_degree"]}</p>

<div class="notice">
    {completion_message}
</div>

<h2>5. Exact Factorization and Reconstruction</h2>

<p class="equation">
    P(x) = {factorization_expression}
</p>

<p>
    Reconstructed polynomial: {reconstructed_polynomial}
</p>

<div class="notice">
    {reconstruction_status}
</div>

<h2>6. Static Visualization</h2>

<img
    class="figure"
    src="data:image/png;base64,{image_data}"
    alt="General polynomial plot"
>

<h2>7. Interactive Visualization</h2>

<p>
    <a href="{interactive_link}" target="_blank" rel="noopener noreferrer">
        Open interactive polynomial visualization
    </a>
</p>

<h2>8. Algorithm Scope and Limitations</h2>

<ul>
    <li>
        Rational roots are discovered using the Rational Root Theorem
        and exact synthetic division.
    </li>
    <li>
        Repeated rational roots are recorded with their multiplicities.
    </li>
    <li>
        The algorithm does not guarantee discovery of irrational
        or complex roots.
    </li>
    <li>
        Numerical residuals use floating-point polynomial evaluation.
    </li>
</ul>

<h2>9. Interpretation</h2>

<p>
    This analysis identifies rational roots that can be extracted
    exactly. The remaining polynomial indicates whether additional
    numerical root-finding methods may be required.
</p>

</body>
</html>
"""

    output_path.write_text(
        report_content,
        encoding="utf-8",
    )

    return output_path
