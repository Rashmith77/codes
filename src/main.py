"""
Main public interface for the mathematical computing laboratory.

This module re-exports the linear algebra operations so that existing
programs can continue importing functions from src.main.
"""

import numpy as np

from src.linear_algebra.basic_operations.matrix_arithmetic import (
    matrix_add,
    matrix_subtract,
    matrix_multiply,
    scalar_multiply,
    matrix_transpose,
    matrix_conjugate_transpose,
    matrix_trace,
    matrix_determinant,
    matrix_slogdet,
    matrix_inverse,
    matrix_norm,
    identity_matrix,
    zero_matrix,
)


def main():
    """Demonstrate the basic linear algebra operations."""

    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])

    B = np.array([
        [5.0, 6.0],
        [7.0, 8.0]
    ])

    print("MATRIX A:\n", A)
    print("\nMATRIX B:\n", B)

    print("\nADDITION:\n", matrix_add(A, B))
    print("\nSUBTRACTION:\n", matrix_subtract(A, B))
    print("\nMULTIPLICATION:\n", matrix_multiply(A, B))
    print("\nTRANSPOSE:\n", matrix_transpose(A))
    print("\nTRACE:", matrix_trace(A))
    print("\nDETERMINANT:", matrix_determinant(A))
    print("\nINVERSE:\n", matrix_inverse(A))
    print("\nFROBENIUS NORM:", matrix_norm(A, ord="fro"))


if __name__ == "__main__":
    main()
