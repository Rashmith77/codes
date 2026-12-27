"""
Static scientific visualizations for the linear algebra pipeline.

Figures:
1. Transformation dashboard:
   - Active vector transformation
   - Similarity transformation
   - Rotation and reflection matrices

2. Quantum and quadratic-form dashboard:
   - Complex quantum-state amplitudes
   - Original and transformed quadratic forms

All figures are generated from the deterministic demonstration results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt


def _validate_results(results: dict[str, Any]) -> dict[str, Any]:
    """Validate the top-level demonstration result structure."""
    if not isinstance(results, dict):
        raise TypeError("Results must be a dictionary.")

    if "demonstrations" not in results:
        raise ValueError("Results must contain 'demonstrations'.")

    demonstrations = results["demonstrations"]

    if not isinstance(demonstrations, dict):
        raise TypeError("'demonstrations' must be a dictionary.")

    if "transformations" not in demonstrations:
        raise ValueError("Transformation demonstration is missing.")

    return demonstrations["transformations"]


def _save_figure(
    figure: plt.Figure,
    output_path: str | Path,
    dpi: int,
) -> Path:
    """Save a figure and close it to release memory."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        figure.savefig(
            destination,
            dpi=dpi,
            bbox_inches="tight",
        )
    finally:
        plt.close(figure)

    return destination


def plot_transformation_dashboard(
    results: dict[str, Any],
    output_path: str | Path,
    dpi: int = 300,
) -> Path:
    """
    Plot active/passive transformations, similarity and geometry.

    Returns the saved PNG path.
    """
    data = _validate_results(results)

    active = data["active_transformation"]
    passive = data["passive_coordinate_change"]
    similarity = data["similarity_transformation"]

    original_vector = np.asarray(active["original_vector"])
    transformed_vector = np.asarray(active["transformed_vector"])

    old_coordinates = np.asarray(passive["old_coordinates"])
    new_coordinates = np.asarray(passive["new_coordinates"])

    original_matrix = np.asarray(similarity["original_matrix"])
    transformed_matrix = np.asarray(similarity["transformed_matrix"])

    rotation = np.asarray(data["rotation_matrix"])
    reflection = np.asarray(data["reflection_matrix"])

    figure, axes = plt.subplots(2, 3, figsize=(16, 10))

    # Panel 1: active vector transformation.
    ax = axes[0, 0]

    ax.quiver(
        0, 0,
        original_vector[0], original_vector[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        label="Original vector",
    )

    ax.quiver(
        0, 0,
        transformed_vector[0], transformed_vector[1],
        angles="xy",
        scale_units="xy",
        scale=1,
        label="Transformed vector",
    )

    all_vectors = np.vstack([
        original_vector,
        transformed_vector,
        np.zeros(2),
    ])

    limit = max(float(np.max(np.abs(all_vectors))) * 1.3, 1.0)

    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Active vector transformation")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()

    # Panel 2: passive coordinate transformation.
    ax = axes[0, 1]

    coordinate_values = np.concatenate([
        old_coordinates,
        new_coordinates,
    ])

    positions = np.arange(len(old_coordinates))
    width = 0.36

    ax.bar(
        positions - width / 2,
        old_coordinates,
        width,
        label="Old coordinates",
    )

    ax.bar(
        positions + width / 2,
        new_coordinates,
        width,
        label="New coordinates",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"Component {index + 1}"
        for index in positions
    ])

    ax.set_title("Passive change of coordinates")
    ax.set_ylabel("Coordinate value")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    # Panel 3: similarity transformation.
    ax = axes[1, 0]

    combined = np.concatenate([
        original_matrix.ravel(),
        transformed_matrix.ravel(),
    ])

    vmax = max(float(np.max(np.abs(combined))), 1.0)

    image = ax.imshow(
        np.hstack([original_matrix, transformed_matrix]),
        cmap="coolwarm",
        vmin=-vmax,
        vmax=vmax,
        aspect="auto",
    )

    ax.set_title("Similarity transformation")
    ax.set_xlabel("Original matrix  |  Transformed matrix")
    ax.set_ylabel("Row index")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["A₁₁", "A₁₂", "A'₁₁", "A'₁₂"])

    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    # Panel 4: rotation matrix.
    ax = axes[1, 1]

    image = ax.imshow(rotation, cmap="coolwarm", aspect="equal")
    ax.set_title("2D rotation matrix")
    ax.set_xlabel("Column index")
    ax.set_ylabel("Row index")
    ax.set_xticks(range(rotation.shape[1]))
    ax.set_yticks(range(rotation.shape[0]))

    for row in range(rotation.shape[0]):
        for column in range(rotation.shape[1]):
            ax.text(
                column, row, f"{rotation[row, column]:.3f}",
                ha="center", va="center",
            )

    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    # Panel 5: reflection matrix.
    ax = axes[1, 2]

    image = ax.imshow(reflection, cmap="coolwarm", aspect="equal")
    ax.set_title("Householder reflection matrix")
    ax.set_xlabel("Column index")
    ax.set_ylabel("Row index")
    ax.set_xticks(range(reflection.shape[1]))
    ax.set_yticks(range(reflection.shape[0]))

    for row in range(reflection.shape[0]):
        for column in range(reflection.shape[1]):
            ax.text(
                column, row, f"{reflection[row, column]:.3f}",
                ha="center", va="center",
            )

    figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    figure.suptitle(
        "Linear Algebra: Transformation Demonstrations",
        fontsize=15,
        fontweight="bold",
    )

    figure.tight_layout(rect=[0, 0, 1, 0.95])

    return _save_figure(figure, output_path, dpi)


def plot_quantum_and_quadratic_forms(
    results: dict[str, Any],
    output_path: str | Path,
    dpi: int = 300,
    grid_points: int = 160,
) -> Path:
    """
    Plot complex quantum amplitudes and quadratic-form basis changes.

    The real and imaginary parts of complex amplitudes are displayed
    separately. Quadratic-form contours use the original and transformed
    coordinate systems, respectively.
    """
    data = _validate_results(results)

    state_data = data["quantum_state_transformation"]
    quadratic_data = data["quadratic_form_transformation"]

    original_state = np.asarray(
        state_data["original_state"],
        dtype=complex,
    )

    transformed_state = np.asarray(
        state_data["transformed_state"],
        dtype=complex,
    )

    original_form = np.asarray(
        quadratic_data["original_form_matrix"],
    )

    transformed_form = np.asarray(
        quadratic_data["transformed_form_matrix"],
    )

    basis = np.asarray(
        quadratic_data["basis_matrix"],
    )

    if original_state.ndim != 1 or transformed_state.ndim != 1:
        raise ValueError("Quantum states must be one-dimensional vectors.")

    if original_state.shape != transformed_state.shape:
        raise ValueError("Original and transformed state dimensions differ.")

    if original_form.shape != (2, 2):
        raise ValueError("This contour visualization requires a 2x2 form.")

    if transformed_form.shape != (2, 2):
        raise ValueError("Transformed quadratic form must be 2x2.")

    if basis.shape != (2, 2):
        raise ValueError("This visualization requires a 2x2 basis matrix.")

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    # Panel 1: complex quantum-state amplitudes.
    ax = axes[0]

    positions = np.arange(len(original_state))
    width = 0.19

    ax.bar(
        positions - 1.5 * width,
        original_state.real,
        width,
        label="Original real",
    )

    ax.bar(
        positions - 0.5 * width,
        original_state.imag,
        width,
        label="Original imaginary",
    )

    ax.bar(
        positions + 0.5 * width,
        transformed_state.real,
        width,
        label="Transformed real",
    )

    ax.bar(
        positions + 1.5 * width,
        transformed_state.imag,
        width,
        label="Transformed imaginary",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"Amplitude {index + 1}"
        for index in positions
    ])

    ax.set_ylabel("Amplitude")
    ax.set_title("Quantum-state amplitudes")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Construct a common numerical interval for contour plots.
    coordinate_limit = 3.0

    x = np.linspace(
        -coordinate_limit,
        coordinate_limit,
        grid_points,
    )

    y = np.linspace(
        -coordinate_limit,
        coordinate_limit,
        grid_points,
    )

    X, Y = np.meshgrid(x, y)

    # Panel 2: original quadratic form in old coordinates.
    ax = axes[1]

    old_value = (
        original_form[0, 0] * X**2
        + (original_form[0, 1] + original_form[1, 0]) * X * Y
        + original_form[1, 1] * Y**2
    )

    contour = ax.contourf(
        X,
        Y,
        np.real(old_value),
        levels=25,
        cmap="viridis",
    )

    ax.set_title("Original quadratic form")
    ax.set_xlabel("Old coordinate 1")
    ax.set_ylabel("Old coordinate 2")
    ax.set_aspect("equal")
    figure.colorbar(contour, ax=ax)

    # Panel 3: transformed quadratic form in new coordinates.
    ax = axes[2]

    new_value = (
        transformed_form[0, 0] * X**2
        + (
            transformed_form[0, 1]
            + transformed_form[1, 0]
        ) * X * Y
        + transformed_form[1, 1] * Y**2
    )

    contour = ax.contourf(
        X,
        Y,
        np.real(new_value),
        levels=25,
        cmap="viridis",
    )

    ax.set_title("Transformed quadratic form")
    ax.set_xlabel("New coordinate 1")
    ax.set_ylabel("New coordinate 2")
    ax.set_aspect("equal")
    figure.colorbar(contour, ax=ax)

    figure.suptitle(
        "Quantum States and Quadratic Forms",
        fontsize=15,
        fontweight="bold",
    )

    figure.tight_layout(rect=[0, 0, 1, 0.93])

    return _save_figure(figure, output_path, dpi)


def generate_linear_algebra_figures(
    results: dict[str, Any],
    output_directory: str | Path,
    run_id: str,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate all current linear-algebra static figures."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    transformation_path = (
        output_directory / f"{run_id}_transformations.png"
    )

    quantum_path = (
        output_directory / f"{run_id}_quantum_quadratic_forms.png"
    )

    return {
        "transformations": plot_transformation_dashboard(
            results,
            transformation_path,
            dpi=dpi,
        ),
        "quantum_quadratic_forms": plot_quantum_and_quadratic_forms(
            results,
            quantum_path,
            dpi=dpi,
        ),
    }
