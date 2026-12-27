"""
Interactive Plotly visualizations for the linear algebra project.

Creates:
1. An interactive transformation dashboard.
2. An interactive quantum-state and quadratic-form dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _get_transformation_data(results: dict[str, Any]) -> dict[str, Any]:
    """Retrieve and validate the transformation demonstration data."""

    try:
        data = results["demonstrations"]["transformations"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "Expected results['demonstrations']['transformations']."
        ) from exc

    required = {
        "active_transformation",
        "passive_coordinate_change",
        "similarity_transformation",
        "rotation_matrix",
        "reflection_matrix",
    }

    missing = required.difference(data)

    if missing:
        raise ValueError(
            f"Missing transformation results: {sorted(missing)}"
        )

    return data


def _get_quantum_data(results: dict[str, Any]) -> dict[str, Any]:
    """Retrieve and validate quantum-state and quadratic-form data."""

    try:
        data = results["demonstrations"]["transformations"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "Expected results['demonstrations']['transformations']."
        ) from exc

    required = {
        "quantum_state_transformation",
        "quadratic_form_transformation",
    }

    missing = required.difference(data)

    if missing:
        raise ValueError(
            f"Missing quantum/quadratic-form results: {sorted(missing)}"
        )

    return data


def _save_html(figure: go.Figure, output_path: Path) -> Path:
    """Save a standalone interactive HTML visualization."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    figure.write_html(
        str(output_path),
        include_plotlyjs=True,
        full_html=True,
        auto_open=False,
    )

    return output_path


def plot_interactive_transformations(
    results: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """
    Generate an interactive dashboard for vector and matrix transformations.
    """

    data = _get_transformation_data(results)

    active = data["active_transformation"]
    passive = data["passive_coordinate_change"]
    similarity = data["similarity_transformation"]

    original_vector = np.asarray(
        active["original_vector"], dtype=float
    ).reshape(-1)

    transformed_vector = np.asarray(
        active["transformed_vector"], dtype=float
    ).reshape(-1)

    old_coordinates = np.asarray(
        passive["old_coordinates"], dtype=float
    ).reshape(-1)

    new_coordinates = np.asarray(
        passive["new_coordinates"], dtype=float
    ).reshape(-1)

    original_matrix = np.asarray(
        similarity["original_matrix"]
    )

    transformed_matrix = np.asarray(
        similarity["transformed_matrix"]
    )

    rotation = np.asarray(data["rotation_matrix"])
    reflection = np.asarray(data["reflection_matrix"])

    if original_vector.size != 2 or transformed_vector.size != 2:
        raise ValueError("The vector dashboard currently expects 2D vectors.")

    if old_coordinates.size != new_coordinates.size:
        raise ValueError("Old and new coordinate dimensions do not match.")

    figure = make_subplots(
        rows=2,
        cols=3,
        subplot_titles=(
            "Active vector transformation",
            "Passive coordinate transformation",
            "Original matrix",
            "Similarity-transformed matrix",
            "Rotation matrix",
            "Householder reflection matrix",
        ),
        specs=[
            [{"type": "xy"}, {"type": "xy"}, {"type": "heatmap"}],
            [{"type": "heatmap"}, {"type": "heatmap"}, {"type": "heatmap"}],
        ],
        horizontal_spacing=0.10,
        vertical_spacing=0.18,
    )

    # Panel 1: original and transformed vectors.
    figure.add_trace(
        go.Scatter(
            x=[0, original_vector[0]],
            y=[0, original_vector[1]],
            mode="lines+markers",
            name="Original vector",
            line=dict(width=4),
            marker=dict(size=9),
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Scatter(
            x=[0, transformed_vector[0]],
            y=[0, transformed_vector[1]],
            mode="lines+markers",
            name="Transformed vector",
            line=dict(width=4, dash="dash"),
            marker=dict(size=9),
        ),
        row=1,
        col=1,
    )

    figure.update_xaxes(title_text="x", row=1, col=1)
    figure.update_yaxes(title_text="y", scaleanchor="x", scaleratio=1, row=1, col=1)

    # Panel 2: old and new coordinates.
    coordinate_indices = list(range(len(old_coordinates)))

    figure.add_trace(
        go.Bar(
            x=coordinate_indices,
            y=old_coordinates,
            name="Old coordinates",
        ),
        row=1,
        col=2,
    )

    figure.add_trace(
        go.Bar(
            x=coordinate_indices,
            y=new_coordinates,
            name="New coordinates",
        ),
        row=1,
        col=2,
    )

    figure.update_xaxes(title_text="Coordinate index", row=1, col=2)
    figure.update_yaxes(title_text="Coordinate value", row=1, col=2)

    # Panel 3: original matrix.
    figure.add_trace(
        go.Heatmap(
            z=np.real(original_matrix),
            colorscale="RdBu",
            colorbar=dict(title="Value", x=0.63),
            name="Original matrix",
            text=np.round(np.real(original_matrix), 5),
            texttemplate="%{text}",
        ),
        row=1,
        col=3,
    )

    # Panel 4: similarity-transformed matrix.
    figure.add_trace(
        go.Heatmap(
            z=np.real(transformed_matrix),
            colorscale="RdBu",
            colorbar=dict(title="Value", x=1.02),
            name="Transformed matrix",
            text=np.round(np.real(transformed_matrix), 5),
            texttemplate="%{text}",
        ),
        row=2,
        col=1,
    )

    # Panel 5: rotation matrix.
    figure.add_trace(
        go.Heatmap(
            z=np.real(rotation),
            colorscale="Viridis",
            colorbar=dict(title="Value", x=0.63),
            name="Rotation matrix",
            text=np.round(np.real(rotation), 5),
            texttemplate="%{text}",
        ),
        row=2,
        col=2,
    )

    # Panel 6: reflection matrix.
    figure.add_trace(
        go.Heatmap(
            z=np.real(reflection),
            colorscale="Cividis",
            colorbar=dict(title="Value", x=1.02),
            name="Reflection matrix",
            text=np.round(np.real(reflection), 5),
            texttemplate="%{text}",
        ),
        row=2,
        col=3,
    )

    figure.update_layout(
        title="Interactive Linear Algebra: Transformations",
        height=850,
        width=1450,
        barmode="group",
        template="plotly_white",
        hovermode="closest",
    )

    return _save_html(figure, Path(output_path))


def plot_interactive_quantum_and_quadratic_forms(
    results: dict[str, Any],
    output_path: str | Path,
    grid_points: int = 160,
) -> Path:
    """
    Generate interactive quantum-state and quadratic-form visualizations.
    """

    if grid_points < 20:
        raise ValueError("grid_points must be at least 20.")

    data = _get_quantum_data(results)

    quantum = data["quantum_state_transformation"]
    quadratic = data["quadratic_form_transformation"]

    original_state = np.asarray(
        quantum["original_state"], dtype=complex
    ).reshape(-1)

    transformed_state = np.asarray(
        quantum["transformed_state"], dtype=complex
    ).reshape(-1)

    original_form = np.asarray(
        quadratic["original_form_matrix"], dtype=float
    )

    transformed_form = np.asarray(
        quadratic["transformed_form_matrix"], dtype=float
    )

    if original_state.size != transformed_state.size:
        raise ValueError("Original and transformed state dimensions differ.")

    if original_form.shape != (2, 2):
        raise ValueError("The quadratic-form plot expects a 2x2 matrix.")

    if transformed_form.shape != (2, 2):
        raise ValueError("The transformed quadratic form must be 2x2.")

    figure = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Quantum-state amplitudes",
            "Original quadratic form",
            "Transformed quadratic form",
        ),
        specs=[[{"type": "xy"}, {"type": "contour"}, {"type": "contour"}]],
        horizontal_spacing=0.12,
    )

    # Panel 1: real and imaginary parts of quantum amplitudes.
    indices = list(range(original_state.size))

    figure.add_trace(
        go.Bar(
            x=indices,
            y=original_state.real,
            name="Original: real",
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Bar(
            x=indices,
            y=original_state.imag,
            name="Original: imaginary",
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Bar(
            x=indices,
            y=transformed_state.real,
            name="Transformed: real",
        ),
        row=1,
        col=1,
    )

    figure.add_trace(
        go.Bar(
            x=indices,
            y=transformed_state.imag,
            name="Transformed: imaginary",
        ),
        row=1,
        col=1,
    )

    figure.update_xaxes(title_text="State component", row=1, col=1)
    figure.update_yaxes(title_text="Amplitude", row=1, col=1)

    # Grid for the two quadratic-form surfaces.
    coordinate = np.linspace(-3.0, 3.0, grid_points)
    x_grid, y_grid = np.meshgrid(coordinate, coordinate)

    points = np.stack(
        [x_grid, y_grid],
        axis=-1,
    )

    original_values = np.einsum(
        "...i,ij,...j->...",
        points,
        original_form,
        points,
    )

    transformed_values = np.einsum(
        "...i,ij,...j->...",
        points,
        transformed_form,
        points,
    )

    # Panel 2: original quadratic form.
    figure.add_trace(
        go.Contour(
            x=coordinate,
            y=coordinate,
            z=original_values,
            colorscale="Viridis",
            contours=dict(showlabels=True),
            colorbar=dict(title="Q(x)", x=0.58),
            name="Original quadratic form",
        ),
        row=1,
        col=2,
    )

    # Panel 3: transformed quadratic form.
    figure.add_trace(
        go.Contour(
            x=coordinate,
            y=coordinate,
            z=transformed_values,
            colorscale="Plasma",
            contours=dict(showlabels=True),
            colorbar=dict(title="Q'(x')", x=1.02),
            name="Transformed quadratic form",
        ),
        row=1,
        col=3,
    )

    figure.update_xaxes(title_text="x", row=1, col=2)
    figure.update_yaxes(title_text="y", scaleanchor="x2", scaleratio=1, row=1, col=2)

    figure.update_xaxes(title_text="x'", row=1, col=3)
    figure.update_yaxes(title_text="y'", scaleanchor="x3", scaleratio=1, row=1, col=3)

    figure.update_layout(
        title="Interactive Linear Algebra: Quantum States and Quadratic Forms",
        height=650,
        width=1550,
        barmode="group",
        template="plotly_white",
        hovermode="closest",
    )

    return _save_html(figure, Path(output_path))


def generate_linear_algebra_interactive(
    results: dict[str, Any],
    output_directory: str | Path,
    run_id: str,
) -> dict[str, Path]:
    """Generate all interactive linear algebra HTML visualizations."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    transformation_path = (
        output_directory / f"{run_id}_transformations.html"
    )

    quantum_path = (
        output_directory / f"{run_id}_quantum_quadratic_forms.html"
    )

    generated = {
        "transformations": plot_interactive_transformations(
            results,
            transformation_path,
        ),
        "quantum_quadratic_forms": (
            plot_interactive_quantum_and_quadratic_forms(
                results,
                quantum_path,
            )
        ),
    }

    return generated
