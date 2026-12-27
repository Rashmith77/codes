"""Proper rotations in two and three dimensions."""

import numbers
import numpy as np


def _validate_angle(angle):
    if isinstance(angle, (bool, np.bool_)) or not isinstance(angle, numbers.Real):
        raise ValueError("Angle must be a real number.")

    angle = float(angle)

    if not np.isfinite(angle):
        raise ValueError("Angle must be finite.")

    return angle


def rotation_matrix_2d(angle):
    """
    Return the counterclockwise 2D rotation matrix.

    The angle is measured in radians.
    """
    angle = _validate_angle(angle)
    c, s = np.cos(angle), np.sin(angle)

    return np.array([
        [c, -s],
        [s, c],
    ])


def rotation_matrix_3d(angle, axis="z"):
    """
    Return a right-handed 3D rotation matrix.

    Parameters
    ----------
    angle : float
        Rotation angle in radians.
    axis : {'x', 'y', 'z'}
        Rotation axis.
    """
    angle = _validate_angle(angle)

    if not isinstance(axis, str) or axis.lower() not in {"x", "y", "z"}:
        raise ValueError("Axis must be 'x', 'y', or 'z'.")

    c, s = np.cos(angle), np.sin(angle)
    axis = axis.lower()

    if axis == "x":
        return np.array([
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ])

    if axis == "y":
        return np.array([
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ])

    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])
