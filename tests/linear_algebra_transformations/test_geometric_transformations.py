import numpy as np
import pytest

from src.linear_algebra.transformations.rotations import (
    rotation_matrix_2d,
    rotation_matrix_3d,
)
from src.linear_algebra.transformations.reflections import (
    householder_reflection,
    reflect_vector,
)
from src.linear_algebra.transformations.scaling import (
    scaling_matrix,
    scale_vector,
)


def test_2d_rotation_by_90_degrees():
    R = rotation_matrix_2d(np.pi / 2)
    result = R @ np.array([1.0, 0.0])

    assert np.allclose(result, [0.0, 1.0])


def test_2d_rotation_is_orthogonal_and_proper():
    R = rotation_matrix_2d(0.73)

    assert np.allclose(R.T @ R, np.eye(2))
    assert np.isclose(np.linalg.det(R), 1.0)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_3d_rotation_is_orthogonal(axis):
    R = rotation_matrix_3d(0.42, axis)

    assert np.allclose(R.T @ R, np.eye(3))
    assert np.isclose(np.linalg.det(R), 1.0)


def test_invalid_rotation_axis_rejected():
    with pytest.raises(ValueError):
        rotation_matrix_3d(0.5, "q")


def test_householder_reflection_is_involutory():
    H = householder_reflection([1.0, 1.0, 0.0])

    assert np.allclose(H @ H, np.eye(3))


def test_householder_reflection_is_symmetric_orthogonal():
    H = householder_reflection([1.0, 2.0, 3.0])

    assert np.allclose(H.T, H)
    assert np.allclose(H.T @ H, np.eye(3))


def test_reflected_vector_lies_in_reflected_direction():
    result = reflect_vector([1.0, 2.0], [1.0, 0.0])

    assert np.allclose(result["reflected_vector"], [-1.0, 2.0])


def test_uniform_scaling():
    S = scaling_matrix(2.0, dimension=3)

    assert np.allclose(S, 2.0 * np.eye(3))


def test_nonuniform_scaling():
    result = scale_vector([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])

    assert np.allclose(result["scaled_vector"], [2.0, 6.0, 12.0])


def test_zero_scaling_is_allowed_as_singular_active_map():
    S = scaling_matrix([1.0, 0.0, 2.0])

    assert np.linalg.matrix_rank(S) == 2


def test_uniform_scaling_requires_dimension():
    with pytest.raises(ValueError):
        scaling_matrix(2.0)


def test_zero_reflection_normal_rejected():
    with pytest.raises(ValueError):
        householder_reflection([0.0, 0.0])
