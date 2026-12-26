"""
Module: polynomial_plots.py

Project:
    Mathematical Computing Laboratory

Purpose:
    Visualize quadratic polynomial equations.

Supported outputs:
    1. Static PNG figures using Matplotlib.
    2. Interactive HTML figures using Plotly.

Mathematical foundation:
    P(x) = ax² + bx + c

The calculated roots are displayed on the graph
to connect numerical solutions with their
geometrical interpretation.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def plot_polynomial_png(
    a: float,
    b: float,
    c: float,
    roots: tuple,
    output_path: str | Path,
    num_points: int = 1000,
) -> Path:
    """
    Generate and save a static PNG plot of a quadratic polynomial.

    Parameters
    ----------
    a, b, c : float
        Coefficients of P(x) = ax² + bx + c.
    roots : tuple
        Roots returned by the quadratic solver.
    output_path : str or Path
        Destination path for the PNG figure.
    num_points : int
        Number of points used to draw the curve.

    Returns
    -------
    Path
        Path of the saved PNG file.
    """

    # Validate the polynomial coefficients.
    if not all(np.isfinite(value) for value in (a, b, c)):
        raise ValueError("Polynomial coefficients must be finite.")

    if a == 0:
        raise ValueError("The leading coefficient 'a' cannot be zero.")

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    # Keep only real roots for plotting on the x-axis.
    real_roots = [
        float(root.real)
        for root in roots
        if abs(complex(root).imag) < 1e-12
    ]

    # Determine a useful x-axis range.
    if real_roots:
        center = sum(real_roots) / len(real_roots)
        spread = max(
            max(abs(root - center) for root in real_roots),
            1.0,
        )
    else:
        # For complex roots, center the plot around the vertex.
        center = -b / (2.0 * a)
        spread = max(abs(center), 1.0)

    x_min = center - 2.5 * spread
    x_max = center + 2.5 * spread

    # Generate x coordinates and evaluate the polynomial.
    x_values = np.linspace(x_min, x_max, num_points)
    y_values = (a * x_values + b) * x_values + c

    # Create the figure.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x_values,
        y_values,
        label=f"P(x) = {a}x² + {b}x + {c}",
        linewidth=2,
    )

    # Mark real roots on the x-axis.
    for index, root in enumerate(real_roots):
        ax.scatter(
            root,
            0,
            s=70,
            zorder=3,
            label=f"Root {index + 1}: {root:.6g}",
        )

    # Add coordinate axes and graph labels.
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("P(x)")
    ax.set_title("Quadratic Polynomial")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    # Create the destination directory if necessary.
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Save and close the figure.
    fig.savefig(destination, dpi=300, bbox_inches="tight")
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
    """
    Generate and save an interactive HTML plot of a quadratic polynomial.

    Users can zoom, pan, hover over the curve, and inspect real roots.

    Parameters
    ----------
    a, b, c : float
        Coefficients of P(x) = ax² + bx + c.
    roots : tuple
        Roots returned by the quadratic solver.
    output_path : str or Path
        Destination path for the HTML file.
    num_points : int
        Number of points used to draw the curve.

    Returns
    -------
    Path
        Path of the saved HTML file.
    """

    # Validate the coefficients and plotting resolution.
    if not all(np.isfinite(value) for value in (a, b, c)):
        raise ValueError("Polynomial coefficients must be finite.")

    if a == 0:
        raise ValueError("The leading coefficient 'a' cannot be zero.")

    if num_points < 2:
        raise ValueError("num_points must be at least 2.")

    # Extract real roots only.
    real_roots = [
        float(complex(root).real)
        for root in roots
        if abs(complex(root).imag) < 1e-12
    ]

    # Determine the plotting interval.
    if real_roots:
        center = sum(real_roots) / len(real_roots)
        spread = max(
            max(abs(root - center) for root in real_roots),
            1.0,
        )
    else:
        center = -b / (2.0 * a)
        spread = max(abs(center), 1.0)

    x_min = center - 2.5 * spread
    x_max = center + 2.5 * spread

    # Evaluate the polynomial over the selected interval.
    x_values = np.linspace(x_min, x_max, num_points)
    y_values = (a * x_values + b) * x_values + c

    # Create an interactive Plotly figure.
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

    # Add real roots as separate markers.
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

    # Configure the interactive layout.
    fig.update_layout(
        title=f"Quadratic Polynomial: {a}x² + {b}x + {c}",
        xaxis_title="x",
        yaxis_title="P(x)",
        template="plotly_white",
        hovermode="closest",
    )

    fig.update_xaxes(zeroline=True, showgrid=True)
    fig.update_yaxes(zeroline=True, showgrid=True)

    # Create the destination directory.
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Export the interactive visualization.
    fig.write_html(
        str(destination),
        include_plotlyjs=True,
        full_html=True,
    )

    return destination
