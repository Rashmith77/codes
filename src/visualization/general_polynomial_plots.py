
"""
Module: general_polynomial_plots.py

Project:
    Mathematical Computing Laboratory

Purpose:
    Generate static and interactive visualizations
    for arbitrary-degree polynomial functions.

Polynomial representation:
    P(x) = a_n*x^n + ... + a_1*x + a_0

Outputs:
    1. PNG scientific visualization.
    2. Interactive HTML visualization.

Numerical evaluation:
    Uses the reusable generalized Horner evaluator.
"""

from pathlib import Path
from numbers import Real, Integral
import math

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from src.polynomial.polynomial_evaluator import evaluate_polynomial


def _validate_plot_inputs(
    coefficients,
    roots,
    num_points,
):
    """
    Validate polynomial plotting inputs.

    Coefficients must be in descending order.
    Roots are optional and may be real or complex.
    """

    if isinstance(coefficients, (str, bytes)):
        raise TypeError("Coefficients must be a numerical sequence.")

    try:
        coefficients = list(coefficients)
    except TypeError as exc:
        raise TypeError("Coefficients must be iterable.") from exc

    if not coefficients:
        raise ValueError("Coefficient sequence cannot be empty.")

    if any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in coefficients
    ):
        raise TypeError("All coefficients must be real numbers.")

    try:
        coefficients = [float(value) for value in coefficients]
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            "Polynomial coefficients must be representable as finite floats."
        ) from exc

    if not all(math.isfinite(value) for value in coefficients):
        raise ValueError("All coefficients must be finite.")

    if coefficients[0] == 0:
        raise ValueError("Leading coefficient cannot be zero.")

    if isinstance(num_points, bool) or not isinstance(num_points, Integral):
        raise TypeError("num_points must be an integer.")

    num_points = int(num_points)

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    if roots is None:
        roots = []
    elif isinstance(roots, (str, bytes)):
        raise TypeError("Roots must be a numerical sequence.")
    else:
        try:
            roots = list(roots)
        except TypeError as exc:
            raise TypeError("Roots must be iterable.") from exc

    validated_roots = []

    for root in roots:
        if isinstance(root, bool) or not isinstance(root, Real) and not isinstance(root, complex):
            raise TypeError("Every root must be real or complex.")

        root = complex(root)

        if not math.isfinite(root.real) or not math.isfinite(root.imag):
            raise ValueError("Roots must be finite.")

        validated_roots.append(root)

    return coefficients, validated_roots


def _group_real_roots(roots):
    """
    Group identical real roots and retain their multiplicities.

    Roots with negligible imaginary components are treated as real.
    Exact float equality is used so distinct nearby roots are not
    accidentally merged.

    Returns
    -------
    list of dict
        Each entry contains a real root value and its multiplicity.
    """

    grouped = {}

    for root in roots:
        if abs(root.imag) > 1e-12:
            continue

        value = float(root.real)
        grouped[value] = grouped.get(value, 0) + 1

    return [
        {"value": value, "multiplicity": multiplicity}
        for value, multiplicity in sorted(grouped.items())
    ]


def _prepare_polynomial_curve(
    coefficients,
    roots,
    num_points,
):
    """
    Generate polynomial plotting coordinates.

    The plotting interval is centered around the
    real roots when available.

    Otherwise, a symmetric interval around zero
    is selected.
    """

    real_roots = [
        root.real
        for root in roots
        if abs(root.imag) <= 1e-12
    ]

    if real_roots:
        # Scale the mean calculation to reduce intermediate overflow.
        root_scale = max(abs(root) for root in real_roots)

        if root_scale == 0.0:
            center = 0.0
            spread = 1.0
        else:
            scaled_roots = [
                root / root_scale for root in real_roots
            ]
            center = (
                math.fsum(scaled_roots) / len(scaled_roots)
            ) * root_scale

            spread = max(
                max(abs(root - center) for root in real_roots),
                1.0,
            )
    else:
        center = 0.0
        spread = 2.0

    x_min = center - 2.5 * spread
    x_max = center + 2.5 * spread

    if not all(
        math.isfinite(value) for value in (x_min, x_max)
    ):
        raise OverflowError(
            "Polynomial plotting interval exceeds finite float range."
        )

    if x_min >= x_max:
        raise ValueError(
            "Polynomial plotting interval must have positive width."
        )

    x_values = np.linspace(
        x_min,
        x_max,
        num_points,
    )

    y_values = np.array(
        [
            evaluate_polynomial(coefficients, x)
            for x in x_values
        ],
        dtype=float,
    )

    if not np.all(np.isfinite(y_values)):
        raise OverflowError(
            "Polynomial plotting generated non-finite values."
        )

    return x_values, y_values, real_roots



def _polynomial_label(coefficients):
    """
    Create a mathematically formatted polynomial expression.

    Example
    -------
    [1, -4, 5, -2] -> P(x) = x^3 - 4x^2 + 5x - 2
    """

    degree = len(coefficients) - 1
    terms = []

    for index, coefficient in enumerate(coefficients):
        power = degree - index

        if coefficient == 0:
            continue

        magnitude = abs(coefficient)

        if power == 0:
            term = f"{magnitude:g}"

        elif power == 1:
            variable_part = "x"
            term = (
                variable_part
                if magnitude == 1
                else f"{magnitude:g}{variable_part}"
            )

        else:
            variable_part = f"x^{power}"
            term = (
                variable_part
                if magnitude == 1
                else f"{magnitude:g}{variable_part}"
            )

        if not terms:
            terms.append(
                term if coefficient > 0 else f"-{term}"
            )
        else:
            sign = " + " if coefficient > 0 else " - "
            terms.append(sign + term)

    if not terms:
        return "P(x) = 0"

    return "P(x) = " + "".join(terms)


def plot_general_polynomial_png(
    coefficients,
    roots=None,
    output_path="results/figures/polynomial_plot.png",
    num_points=1000,
):
    """
    Generate a static PNG visualization.

    Parameters
    ----------
    coefficients : sequence
        Polynomial coefficients in descending order.
    roots : sequence, optional
        Calculated real or complex roots.
    output_path : str or Path
        Destination of the PNG image.
    num_points : int
        Number of points used to construct the curve.

    Returns
    -------
    Path
        Saved PNG path.
    """

    coefficients, roots = _validate_plot_inputs(
        coefficients,
        roots,
        num_points,
    )

    x_values, y_values, real_roots = _prepare_polynomial_curve(
        coefficients,
        roots,
        num_points,
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x_values,
        y_values,
        linewidth=2,
        label=_polynomial_label(coefficients),
    )

    grouped_roots = _group_real_roots(roots)

    for index, item in enumerate(grouped_roots):
        root = item["value"]
        multiplicity = item["multiplicity"]

        label = f"Root {index + 1}: {root:.8g}"
        if multiplicity > 1:
            label += f" (multiplicity {multiplicity})"

        ax.scatter(
            root,
            0,
            s=70,
            zorder=3,
            label=label,
        )

    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)

    ax.set_xlabel("x")
    ax.set_ylabel("P(x)")
    ax.set_title("General Polynomial Visualization")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    destination = Path(output_path)
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return destination


def plot_general_polynomial_html(
    coefficients,
    roots=None,
    output_path="results/html/polynomial_plot.html",
    num_points=1000,
):
    """
    Generate an interactive HTML polynomial visualization.

    Supports zooming, panning, hovering and root inspection.

    Parameters
    ----------
    coefficients : sequence
        Polynomial coefficients in descending order.
    roots : sequence, optional
        Calculated real or complex roots.
    output_path : str or Path
        Destination of the HTML file.
    num_points : int
        Number of points used to construct the curve.

    Returns
    -------
    Path
        Saved interactive HTML path.
    """

    coefficients, roots = _validate_plot_inputs(
        coefficients,
        roots,
        num_points,
    )

    x_values, y_values, real_roots = _prepare_polynomial_curve(
        coefficients,
        roots,
        num_points,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name="Polynomial",
            hovertemplate=(
                "x = %{x:.8g}<br>"
                "P(x) = %{y:.8g}"
                "<extra></extra>"
            ),
        )
    )

    grouped_roots = _group_real_roots(roots)

    if grouped_roots:
        root_values = [
            item["value"] for item in grouped_roots
        ]
        multiplicities = [
            item["multiplicity"] for item in grouped_roots
        ]

        fig.add_trace(
            go.Scatter(
                x=root_values,
                y=[0.0] * len(root_values),
                mode="markers",
                name="Real roots",
                marker=dict(size=11),
                customdata=multiplicities,
                hovertemplate=(
                    "Root = %{x:.8g}<br>"
                    "Multiplicity = %{customdata}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=_polynomial_label(coefficients),
        xaxis_title="x",
        yaxis_title="P(x)",
        template="plotly_white",
        hovermode="closest",
    )

    fig.update_xaxes(
        zeroline=True,
        showgrid=True,
    )

    fig.update_yaxes(
        zeroline=True,
        showgrid=True,
    )

    destination = Path(output_path)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.write_html(
        str(destination),
        include_plotlyjs=True,
        full_html=True,
    )

    return destination
