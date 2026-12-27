"""
Linear Algebra Computational Library.

A unified public interface for numerical linear algebra, including:

- Matrix arithmetic and validation.
- Vector spaces, rank, nullity and subspaces.
- Linear-system solvers and diagnostics.
- Eigenvalues, eigenspaces and multiplicities.
- Matrix diagonalization.
- LU, QR, Cholesky and SVD decompositions.
- Orthogonal, unitary, Hermitian and normal matrices.
- Matrix functions.
- Numerical conditioning, sensitivity and stability.
"""

from src.linear_algebra.basic_operations import *
from src.linear_algebra.basic_operations import __all__ as _basic_all

from src.linear_algebra.vector_spaces import *
from src.linear_algebra.vector_spaces import __all__ as _vector_all

from src.linear_algebra.linear_systems import *
from src.linear_algebra.linear_systems import __all__ as _systems_all

from src.linear_algebra.eigenvalues import *
from src.linear_algebra.eigenvalues import __all__ as _eigen_all

from src.linear_algebra.diagonalization import *
from src.linear_algebra.diagonalization import __all__ as _diagonalization_all

from src.linear_algebra.decompositions import *
from src.linear_algebra.decompositions import __all__ as _decomposition_all

from src.linear_algebra.matrix_properties import *
from src.linear_algebra.matrix_properties import __all__ as _properties_all

from src.linear_algebra.matrix_functions import *
from src.linear_algebra.matrix_functions import __all__ as _functions_all

from src.linear_algebra.numerical_analysis import *
from src.linear_algebra.numerical_analysis import __all__ as _numerical_all

from src.linear_algebra.transformations import *
from src.linear_algebra.transformations import __all__ as _transformations_all

__all__ = list(dict.fromkeys(
    _basic_all
    + _vector_all
    + _systems_all
    + _eigen_all
    + _diagonalization_all
    + _decomposition_all
    + _properties_all
    + _functions_all
    + _numerical_all
    + _transformations_all
))
