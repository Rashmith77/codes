
import numpy as np


# =====================================
# MATRIX ALGEBRA MODULE
# =====================================

def matrix_add(A, B):
    """Add two matrices."""
    if A.shape != B.shape:
        raise ValueError("Matrices must have the same dimensions.")

    return A + B


def matrix_subtract(A, B):
    """Subtract matrix B from matrix A."""
    if A.shape != B.shape:
        raise ValueError("Matrices must have the same dimensions.")

    return A - B


def matrix_multiply(A, B):
    """Multiply two matrices."""
    if A.shape[1] != B.shape[0]:
        raise ValueError("Incompatible matrix dimensions.")

    return A @ B


def matrix_determinant(A):
    """Calculate the determinant of a square matrix."""
    if A.shape[0] != A.shape[1]:
        raise ValueError("Determinant requires a square matrix.")

    return np.linalg.det(A)


def matrix_inverse(A):
    """Calculate the inverse of a square matrix."""
    if A.shape[0] != A.shape[1]:
        raise ValueError("Inverse requires a square matrix.")

    if np.isclose(np.linalg.det(A), 0):
        raise ValueError("Matrix is singular. Inverse does not exist.")

    return np.linalg.inv(A)


# =====================================
# MAIN PROGRAM
# =====================================

def main():

    A = np.array([
        [2, 3],
        [1, 4]
    ], dtype=float)

    B = np.array([
        [3, 1],
        [5, 2]
    ], dtype=float)

    print("Matrix A:\n", A)
    print("\nMatrix B:\n", B)

    print("\nAddition:\n", matrix_add(A, B))
    print("\nSubtraction:\n", matrix_subtract(A, B))
    print("\nMultiplication:\n", matrix_multiply(A, B))

    print("\nDeterminant of A:", matrix_determinant(A))

    print("\nInverse of A:\n", matrix_inverse(A))


if __name__ == "__main__":
    main()

