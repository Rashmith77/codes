
import pytest

from src.visualization.general_polynomial_plots import (
    plot_general_polynomial_png,
    plot_general_polynomial_html,
)


def test_png_plot_creation(tmp_path):
    """Test generation of a cubic polynomial PNG."""
    output = tmp_path / "cubic.png"

    result = plot_general_polynomial_png(
        [1, -6, 11, -6],
        roots=[1, 2, 3],
        output_path=output,
    )

    assert result == output
    assert output.is_file()
    assert output.stat().st_size > 0


def test_html_plot_creation(tmp_path):
    """Test generation of an interactive cubic HTML plot."""
    output = tmp_path / "cubic.html"

    result = plot_general_polynomial_html(
        [1, -6, 11, -6],
        roots=[1, 2, 3],
        output_path=output,
    )

    assert result == output
    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_without_roots(tmp_path):
    """Test plotting when roots are unavailable."""
    output = tmp_path / "no_roots.png"

    plot_general_polynomial_png(
        [1, 0, 1],
        output_path=output,
    )

    assert output.is_file()


def test_empty_coefficients_rejected(tmp_path):
    with pytest.raises(ValueError):
        plot_general_polynomial_png(
            [],
            output_path=tmp_path / "invalid.png",
        )


def test_zero_leading_coefficient_rejected(tmp_path):
    with pytest.raises(ValueError):
        plot_general_polynomial_png(
            [0, 1, 2],
            output_path=tmp_path / "invalid.png",
        )


def test_non_finite_coefficients_rejected(tmp_path):
    with pytest.raises(ValueError):
        plot_general_polynomial_png(
            [1, float("inf"), 2],
            output_path=tmp_path / "invalid.png",
        )


def test_invalid_root_rejected(tmp_path):
    with pytest.raises(TypeError):
        plot_general_polynomial_png(
            [1, 0, -1],
            roots=["invalid"],
            output_path=tmp_path / "invalid.png",
        )


def test_invalid_num_points_rejected(tmp_path):
    with pytest.raises(ValueError):
        plot_general_polynomial_png(
            [1, 0, -1],
            num_points=1,
            output_path=tmp_path / "invalid.png",
        )


def test_complex_roots_are_accepted(tmp_path):
    """Complex roots should not be treated as real intercepts."""
    output = tmp_path / "complex_roots.png"

    result = plot_general_polynomial_png(
        [1, 0, 1],
        roots=[1j, -1j],
        output_path=output,
    )

    assert result.is_file()


def test_repeated_roots_are_accepted(tmp_path):
    """Repeated roots should not cause plotting errors."""
    output = tmp_path / "repeated_roots.png"

    result = plot_general_polynomial_png(
        [1, -2, 1],
        roots=[1, 1],
        output_path=output,
    )

    assert result.is_file()


def test_html_plot_without_roots(tmp_path):
    """Interactive plotting should work without known roots."""
    output = tmp_path / "no_roots.html"

    result = plot_general_polynomial_html(
        [1, 0, 1],
        output_path=output,
    )

    assert result.is_file()
    assert result.stat().st_size > 0


def test_non_finite_roots_rejected(tmp_path):
    """NaN and infinite roots must be rejected."""
    with pytest.raises(ValueError):
        plot_general_polynomial_png(
            [1, 0, -1],
            roots=[float("nan")],
            output_path=tmp_path / "invalid.png",
        )


@pytest.mark.parametrize("coefficients", [
    [True, 0, 1],
    ["1", 0, 1],
])
def test_invalid_coefficient_types_rejected(
    tmp_path, coefficients
):
    """Boolean and string coefficients must be rejected."""
    with pytest.raises(TypeError):
        plot_general_polynomial_png(
            coefficients,
            output_path=tmp_path / "invalid.png",
        )


@pytest.mark.parametrize("num_points", [
    True,
    10.5,
    "100",
])
def test_invalid_num_points_types_rejected(
    tmp_path, num_points
):
    """Plot resolution must be an integer, not bool or float."""
    with pytest.raises(TypeError):
        plot_general_polynomial_png(
            [1, 0, -1],
            num_points=num_points,
            output_path=tmp_path / "invalid.png",
        )



from src.visualization.general_polynomial_plots import _polynomial_label


@pytest.mark.parametrize(
    "coefficients, expected",
    [
        ([1, -4, 5, -2], "P(x) = x^3 - 4x^2 + 5x - 2"),
        ([1, 0, -3], "P(x) = x^2 - 3"),
        ([2, 1], "P(x) = 2x + 1"),
        ([0, 0, 5], "P(x) = 5"),
        ([0, 0, 0], "P(x) = 0"),
        ([-1, 1], "P(x) = -x + 1"),
    ],
)
def test_polynomial_label_formatting(coefficients, expected):
    assert _polynomial_label(coefficients) == expected


def test_numpy_integer_num_points_accepted(tmp_path):
    """NumPy integer values should be accepted as plot resolution."""
    import numpy as np

    output = tmp_path / "numpy_integer.png"

    result = plot_general_polynomial_png(
        [1, 0, -1],
        output_path=output,
        num_points=np.int64(500),
    )

    assert result.is_file()


def test_extremely_large_coefficient_rejected(tmp_path):
    """Coefficients outside float range should raise a clear error."""
    with pytest.raises(ValueError, match="representable as finite floats"):
        plot_general_polynomial_png(
            [10**1000, 1],
            output_path=tmp_path / "overflow.png",
        )


@pytest.mark.parametrize(
    "plot_function, extension",
    [
        (plot_general_polynomial_png, "png"),
        (plot_general_polynomial_html, "html"),
    ],
)
def test_tiny_nonzero_imaginary_roots_are_not_real(
    tmp_path, monkeypatch, plot_function, extension
):
    """A nonzero imaginary component must not create an x-intercept marker."""
    import matplotlib.axes
    import plotly.graph_objects as go

    output = tmp_path / f"complex.{extension}"
    roots = [2.0 + 1e-13j, 2.0 - 1e-13j]

    if extension == "png":
        markers = []
        monkeypatch.setattr(
            matplotlib.axes.Axes,
            "scatter",
            lambda self, *args, **kwargs: markers.append(args),
        )
        plot_function([1, -4, 4], roots, output)
        assert markers == []
    else:
        figures = []
        monkeypatch.setattr(
            go.Figure,
            "write_html",
            lambda self, *args, **kwargs: figures.append(self),
        )
        plot_function([1, -4, 4], roots, output)
        assert len(figures[0].data) == 1


def test_general_png_figure_closed_when_save_fails(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import matplotlib.figure

    figures = []
    original_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        fig, ax = original_subplots(*args, **kwargs)
        figures.append(fig)
        return fig, ax

    def fail_save(*args, **kwargs):
        raise OSError("simulated save failure")

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", fail_save)

    with pytest.raises(OSError, match="simulated save failure"):
        plot_general_polynomial_png(
            [1, 0, -1], [-1, 1], tmp_path / "failure.png"
        )

    assert figures
    assert not plt.fignum_exists(figures[0].number)
