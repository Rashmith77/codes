import numpy as np

from src.linear_algebra.basic_operations.matrix_validation import validate_matrix
from src.linear_algebra.linear_systems.numerical_validation import validate_tolerance
from src.linear_algebra.linear_systems.stable_norms import stable_matrix_spectral_norm


def analyze_definiteness(matrix, tolerance=None):
    """Classify a Hermitian matrix using its scaled eigenvalues."""
    A = validate_matrix(matrix, square=True)
    n = A.shape[0]

    tolerance = validate_tolerance(
        tolerance, np.finfo(float).eps * n * 100
    )

    scale = float(np.max(np.abs(A)))
    if scale == 0.0:
        eigenvalues = np.zeros(n)
        hermitian_error = 0.0
        eigenvalue_tolerance = 0.0
    else:
        # Work with a dimensionless matrix to avoid overflow and
        # underflow during Hermitian checks and eigenvalue computation.
        B = A / scale
        hermitian_error = stable_matrix_spectral_norm(B - B.conj().T)

        if hermitian_error > tolerance * stable_matrix_spectral_norm(B):
            raise ValueError("Matrix must be Hermitian.")

        B_hermitian = (B + B.conj().T) / 2

        try:
            scaled_eigenvalues = np.linalg.eigvalsh(B_hermitian)
        except np.linalg.LinAlgError as error:
            raise RuntimeError(
                "Hermitian eigenvalue computation failed."
            ) from error

        eigenvalue_tolerance = tolerance
        with np.errstate(over="ignore"):
            eigenvalues = scaled_eigenvalues * scale
            hermitian_error = hermitian_error * scale

    # Classify in normalized coordinates, not by multiplying the
    # tolerance by the original matrix scale.
    if scale == 0.0:
        positive = np.zeros(n, dtype=bool)
        negative = np.zeros(n, dtype=bool)
    else:
        positive = scaled_eigenvalues > tolerance
        negative = scaled_eigenvalues < -tolerance

    zero = ~(positive | negative)

    if np.all(positive):
        classification = "positive_definite"
    elif np.all(positive | zero):
        classification = "positive_semidefinite"
    elif np.all(negative):
        classification = "negative_definite"
    elif np.all(negative | zero):
        classification = "negative_semidefinite"
    else:
        classification = "indefinite"

    return {
        "eigenvalues": eigenvalues,
        "eigenvalue_tolerance": eigenvalue_tolerance * scale,
        "classification": classification,
        "is_positive_definite": classification == "positive_definite",
        "is_positive_semidefinite": classification in (
            "positive_definite", "positive_semidefinite"
        ),
        "is_negative_definite": classification == "negative_definite",
        "is_negative_semidefinite": classification in (
            "negative_definite", "negative_semidefinite"
        ),
        "is_indefinite": classification == "indefinite",
        "hermitian_error": hermitian_error,
    }


def is_positive_definite(matrix, tolerance=None):
    """Return whether a matrix is numerically positive definite."""
    return analyze_definiteness(matrix, tolerance)["is_positive_definite"]


def is_positive_semidefinite(matrix, tolerance=None):
    """Return whether a matrix is numerically positive semidefinite."""
    return analyze_definiteness(matrix, tolerance)["is_positive_semidefinite"]
