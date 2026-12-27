"""Householder reflections across hyperplanes through the origin."""

import numpy as np

from src.linear_algebra.transformations.transformation_validation import (
    validate_vector,
)


def householder_reflection(normal):
    """
    Construct the reflection matrix across the hyperplane n†x = 0.

    For a nonzero real or complex normal vector n:

        H = I - 2 n n† / (n† n)

    H is Hermitian and unitary. For real vectors it is also
    symmetric and orthogonal.
    """
    n = validate_vector(normal, name="Hyperplane normal")

    if np.iscomplexobj(n):
        raise ValueError(
            "This geometric reflection currently requires a real normal."
        )

    scale = float(np.max(np.abs(n)))

    if scale == 0.0:
        raise ValueError("Hyperplane normal must be nonzero.")

    # Normalize before forming the outer product to reduce overflow.
    normalized = n / scale
    norm_squared = float(np.dot(normalized, normalized))

    H = (
        np.eye(n.size)
        - 2.0 * np.outer(normalized, normalized) / norm_squared
    )

    return H


def reflect_vector(vector, normal):
    """Reflect a real vector across the hyperplane defined by normal."""
    v = validate_vector(vector, name="Vector")
    n = validate_vector(normal, name="Hyperplane normal")

    if np.iscomplexobj(v) or np.iscomplexobj(n):
        raise ValueError("Geometric reflection requires real vectors.")

    if v.size != n.size:
        raise ValueError("Vector and normal must have equal dimensions.")

    H = householder_reflection(n)

    return {
        "reflection_matrix": H,
        "original_vector": v,
        "reflected_vector": H @ v,
    }
