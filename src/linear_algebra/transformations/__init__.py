"""Public API for linear and geometric transformations."""

from src.linear_algebra.transformations.vector_transformations import (
    apply_linear_transformation,
    change_vector_coordinates,
    transform_vector_basis,
)

from src.linear_algebra.transformations.similarity_transformations import (
    similarity_transform,
)

from src.linear_algebra.transformations.unitary_transformations import (
    transform_quantum_state,
    unitary_operator_transform,
)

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

from src.linear_algebra.transformations.quadratic_forms import (
    transform_quadratic_form,
)

__all__ = [
    "apply_linear_transformation",
    "change_vector_coordinates",
    "transform_vector_basis",
    "similarity_transform",
    "transform_quantum_state",
    "unitary_operator_transform",
    "rotation_matrix_2d",
    "rotation_matrix_3d",
    "householder_reflection",
    "reflect_vector",
    "scaling_matrix",
    "scale_vector",
    "transform_quadratic_form",
]
