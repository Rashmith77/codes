"""
Visualize quadratic polynomial equations using Matplotlib and Plotly.
"""

from pathlib import Path
from numbers import Real, Integral
import math

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def _validate_inputs(a, b, c, roots, num_points):
    """Validate coefficients, roots and plotting resolution."""
    coefficients = (a, b, c)

    if any(isinstance(value, bool) or not isinstance(value, Real)
           for value in coefficients):
        raise TypeError("Polynomial coefficients must be real numbers.")

    try:
        a, b, c = (float(value) for value in coefficients)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Polynomial coefficients must be finite floats.") from exc

    if not all(math.isfinite(value) for value in (a, b, c)):
        raise ValueError("Polynomial coefficients must be finite.")

    if a == 0:
        raise ValueError("The leading coefficient 'a' cannot be zero.")

    if (
        isinstance(num_points, bool)
        or not isinstance(num_points, Integral)
        or num_points < 2
    ):
        raise ValueError("num_points must be an integer of at least 2.")

    num_points = int(num_points)

    if isinstance(roots, (str, bytes)) or roots is None:
        raise TypeError("Roots must be a numerical sequence.")

    try:
        roots = list(roots)
    except TypeError as exc:
        raise TypeError("Roots must be an iterable numerical sequence.") from exc

    validated_roots = []
    for root in roots:
        if isinstance(root, bool) or not (
            isinstance(root, Real) or isinstance(root, complex)
        ):
            raise TypeError("Every root must be real or complex.")

        try:
            root = complex(root)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Roots must be finite real or complex numbers.") from exc

        if not math.isfinite(root.real) or not math.isfinite(root.imag):
            raise ValueError("Roots must be finite.")

        validated_roots.append(root)

    return (a, b, c), validated_roots, num_points


def _prepare_curve(a, b, c, roots, num_points):
    """Construct finite plotting coordinates and identify real roots."""
    real_roots = [root.real for root in roots if root.imag == 0.0]

    if real_roots:
        center = sum(real_roots) / len(real_roots)
        spread = max(max(abs(root - center) for root in real_roots), 1.0)
    else:
        center = -b / (2.0 * a)
        spread = max(abs(center), 1.0)

    x_min = center - 2.5 * spread
    x_max = center + 2.5 * spread

    if not math.isfinite(x_min) or not math.isfinite(x_max):
        raise OverflowError("Plotting interval contains non-finite values.")

    x_values = np.linspace(x_min, x_max, num_points)

    with np.errstate(over="ignore", invalid="ignore"):
        y_values = (a * x_values + b) * x_values + c

    if not np.all(np.isfinite(y_values)):
        raise OverflowError("Polynomial plotting generated non-finite values.")

    return x_values, y_values, real_roots


def plot_polynomial_png(
    a: float,
    b: float,
    c: float,
    roots: tuple,
    output_path: str | Path,
    num_points: int = 1000,
) -> Path:
    """Generate and save a static PNG plot of a quadratic polynomial."""
    (a, b, c), roots, num_points = _validate_inputs(
        a, b, c, roots, num_points
    )
    x_values, y_values, real_roots = _prepare_curve(
        a, b, c, roots, num_points
    )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        ax.plot(
            x_values,
            y_values,
            label=f"P(x) = {a}x² + {b}x + {c}",
            linewidth=2,
        )

        for index, root in enumerate(real_roots):
            ax.scatter(
                root, 0, s=70, zorder=3,
                label=f"Root {index + 1}: {root:.6g}",
            )

        ax.axhline(0, linewidth=0.8)
        ax.axvline(0, linewidth=0.8)
        ax.set_xlabel("x")
        ax.set_ylabel("P(x)")
        ax.set_title("Quadratic Polynomial")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(destination, format="png", dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return destination


def plot_polynomial_html(
    a: float,
    b: float,
    c: float,
    roots: tuple,
    output_path: str | Path,
    num_points: int = 1000,
) -> Path:
    """Generate and save an interactive HTML plot of a quadratic polynomial."""
    (a, b, c), roots, num_points = _validate_inputs(
        a, b, c, roots, num_points
    )
    x_values, y_values, real_roots = _prepare_curve(
        a, b, c, roots, num_points
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines",
            name="Polynomial",
            hovertemplate="x = %{x:.6g}<br>P(x) = %{y:.6g}<extra></extra>",
        )
    )

    if real_roots:
        fig.add_trace(
            go.Scatter(
                x=real_roots,
                y=[0.0] * len(real_roots),
                mode="markers",
                name="Real roots",
                marker=dict(size=11, symbol="circle"),
                hovertemplate="Root: %{x:.8g}<extra></extra>",
            )
        )

    fig.update_layout(
        title=f"Quadratic Polynomial: {a}x² + {b}x + {c}",
        xaxis_title="x",
        yaxis_title="P(x)",
        template="plotly_white",
        hovermode="closest",
    )
    fig.update_xaxes(zeroline=True, showgrid=True)
    fig.update_yaxes(zeroline=True, showgrid=True)

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(
        str(destination),
        include_plotlyjs=True,
        full_html=True,
    )
    return destination
