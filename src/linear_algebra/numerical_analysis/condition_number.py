import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix


def matrix_condition_number(matrix, norm_type=2):
    """Calculate a scale-invariant matrix condition number.

    Rectangular matrices support the spectral (2-)condition number.
    The 1-, Frobenius-, and infinity-norm condition numbers require
    a square matrix.
    """
    A = validate_matrix(matrix)

    if norm_type not in (1, 2, "fro", np.inf):
        raise ValueError("norm_type must be 1, 2, 'fro', or np.inf.")

    if norm_type != 2 and A.shape[0] != A.shape[1]:
        raise ValueError(
            "Norm types 1, 'fro', and infinity require a square matrix."
        )

    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        singular_values = np.zeros(min(A.shape))
        return {
            "condition_number": float("inf"),
            "norm_type": norm_type,
            "singular_values": singular_values,
            "scaled_singular_values": singular_values.copy(),
            "numerical_rank": 0,
            "rank_tolerance": 0.0,
            "scaled_rank_tolerance": 0.0,
            "smallest_singular_value": 0.0,
            "is_ill_conditioned": True,
        }

    # Singular values and condition numbers are computed from A/scale.
    # The condition number is unchanged by nonzero scalar multiplication.
    B = A / scale

    try:
        singular_values = np.linalg.svd(B, compute_uv=False)
        if norm_type == 2:
            condition = (
                float("inf")
                if singular_values[-1] == 0.0
                else float(singular_values[0] / singular_values[-1])
            )
        else:
            condition = float(np.linalg.cond(B, p=norm_type))
    except np.linalg.LinAlgError as error:
        raise RuntimeError("Condition-number computation failed.") from error

    # The SVD was performed on the scaled matrix B=A/scale.
    # Keep its threshold for comparisons with scaled singular values.
    scaled_rank_tolerance = (
        max(A.shape) * np.finfo(float).eps * singular_values[0]
    )

    numerical_rank = int(
        np.count_nonzero(singular_values > scaled_rank_tolerance)
    )

    # Convert the threshold back to the original matrix scale so that
    # rank_tolerance and the returned original singular_values are comparable.
    with np.errstate(over="ignore"):
        rank_tolerance = float(scaled_rank_tolerance * scale)

    if numerical_rank < min(A.shape):
        condition = float("inf")

    with np.errstate(over="ignore"):
        original_singular_values = singular_values * scale
    smallest = float(original_singular_values[-1])

    return {
        "condition_number": condition,
        "norm_type": norm_type,
        "singular_values": original_singular_values,
        "scaled_singular_values": singular_values,
        "numerical_rank": numerical_rank,
        "rank_tolerance": rank_tolerance,
        "scaled_rank_tolerance": scaled_rank_tolerance,
        "smallest_singular_value": smallest,
        "is_ill_conditioned": (
            not np.isfinite(condition) or condition > 1e10
        ),
    }
