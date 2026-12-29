
import math

import pytest

from src.visualization.general_polynomial_plots import (
    plot_general_polynomial_png,
    plot_general_polynomial_html,
    _group_real_roots,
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


def test_group_real_roots_preserves_distinct_roots():
    result = _group_real_roots([
        complex(1, 0),
        complex(2, 0),
        complex(3, 0),
    ])

    assert result == [
        {"value": 1.0, "multiplicity": 1},
        {"value": 2.0, "multiplicity": 1},
        {"value": 3.0, "multiplicity": 1},
    ]


def test_group_real_roots_counts_repeated_roots():
    result = _group_real_roots([
        complex(1, 0),
        complex(1, 0),
        complex(2, 0),
        complex(2, 0),
        complex(2, 0),
    ])

    assert result == [
        {"value": 1.0, "multiplicity": 2},
        {"value": 2.0, "multiplicity": 3},
    ]


def test_group_real_roots_handles_negative_roots():
    result = _group_real_roots([
        complex(-2, 0),
        complex(-2, 0),
        complex(1, 0),
    ])

    assert result == [
        {"value": -2.0, "multiplicity": 2},
        {"value": 1.0, "multiplicity": 1},
    ]


def test_group_real_roots_excludes_complex_roots():
    result = _group_real_roots([
        complex(1, 0),
        complex(0, 1),
        complex(0, -1),
    ])

    assert result == [
        {"value": 1.0, "multiplicity": 1},
    ]


def test_group_real_roots_accepts_empty_input():
    assert _group_real_roots([]) == []


def test_plot_interval_rejects_overflowing_root_range():
    from src.visualization.general_polynomial_plots import (
        _prepare_polynomial_curve,
    )

    with pytest.raises(
        OverflowError,
        match="interval exceeds finite float range",
    ):
        _prepare_polynomial_curve(
            [1.0, 0.0],
            [complex(1e308, 0), complex(-1e308, 0)],
            100,
        )


def test_plot_interval_rejects_unrepresentable_width():
    from src.visualization.general_polynomial_plots import (
        _prepare_polynomial_curve,
    )

    with pytest.raises(
        ValueError,
        match="positive width",
    ):
        _prepare_polynomial_curve(
            [1.0, 0.0],
            [complex(1e308, 0), complex(1e308, 0)],
            100,
        )


def test_plot_interval_without_roots_remains_finite():
    from src.visualization.general_polynomial_plots import (
        _prepare_polynomial_curve,
    )

    x_values, y_values, real_roots = _prepare_polynomial_curve(
        [1.0, 0.0, 1.0],
        [],
        100,
    )

    assert len(x_values) == 100
    assert len(y_values) == 100
    assert real_roots == []
    assert all(math.isfinite(value) for value in x_values)
    assert all(math.isfinite(value) for value in y_values)
