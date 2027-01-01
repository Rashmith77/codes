# Mathematical Computing Laboratory

A structured scientific-computing laboratory for implementing mathematical methods, numerical algorithms, and computational mathematics using Python.

The project emphasizes mathematical correctness, numerical reliability, reproducibility, automated testing, and scientific interpretation.

## Project Goals

- Translate mathematical problems into computational algorithms.
- Develop reusable, documented Python implementations.
- Understand numerical accuracy and floating-point limitations.
- Verify computational results using analytical methods and residual analysis.
- Build comprehensive automated test suites.
- Generate scientific figures and interactive visualizations.
- Export numerical results and generate reproducible analysis reports.

## Implemented Modules

### Module 01 — Linear Algebra and Matrix Computation

A collection of mathematical and numerical methods for working with matrices, vectors, linear systems, and linear transformations.

Implemented areas include:

- Matrix and vector operations.
- Matrix properties and classifications.
- Vector spaces and subspaces.
- Matrix decompositions: LU, QR, Cholesky, and SVD.
- Linear systems and solution verification.
- Eigenvalues, eigenvectors, and eigenspaces.
- Matrix diagonalization.
- Linear transformations.
- Matrix functions.
- Numerical analysis, conditioning, and stability.

### Module 02 — Quadratic Equation Solver

Solves equations of the form:

\[
ax^2+bx+c=0,\quad a\ne0
\]

Features:

- Coefficient validation.
- Discriminant calculation.
- Real and complex root classification.
- Numerically stable real-root calculation.
- High-precision intermediate arithmetic.
- Absolute and normalized residual verification.
- Automated tests and analysis reports.

### Module 03 — Higher-Degree Polynomial Equations

Implements exact rational-root extraction and computational analysis for higher-degree polynomial equations.

Features:

- Rational Root Theorem and candidate generation.
- Exact rational arithmetic using fractions.
- Synthetic division and zero-root extraction.
- Repeated roots and multiplicity analysis.
- Polynomial evaluation using Horner's method.
- Absolute and normalized numerical residual verification.
- Exact factorization and polynomial reconstruction verification.
- Identification of unresolved polynomial factors.
- Root classification and multiplicity-aware analysis.
- PNG and interactive Plotly visualizations.
- JSON and CSV exports.
- HTML analysis reports.
- Unique execution archives and environment metadata.
- SHA-256 input and output integrity verification.

**Limitation:** This module extracts rational roots exactly. It does not claim to find every irrational or complex root.

### Module 04 — Numerical Root-Finding Methods

Implemented methods:
- Bisection, Regula Falsi, and Fixed-Point Iteration.
- Newton-Raphson and Secant.
- Brent and Ridder.
- Convergence and residual analysis.
- SciPy comparisons and robustness benchmarks.
- JSON/CSV exports, plots, and HTML reports.

Validation: 35/35 standard benchmark runs passed. Robustness evaluation: 108/112 experiments passed (96.43%).

## Project Structure

```text
mathematical-computing-lab/
├── docs/
│   ├── algorithms/
│   │   └── linear_algebra/
│   ├── methodology/
│   │   └── linear_algebra/
│   └── theory/
│       └── linear_algebra/
├── logs/
├── results/
│   ├── figures/
│   ├── html/
│   ├── reports/
│   └── tables/
├── src/
│   ├── linear_algebra/
│   │   ├── basic_operations/
│   │   ├── decompositions/
│   │   ├── diagonalization/
│   │   ├── eigenvalues/
│   │   ├── linear_systems/
│   │   ├── matrix_functions/
│   │   ├── matrix_properties/
│   │   ├── numerical_analysis/
│   │   ├── transformations/
│   │   └── vector_spaces/
│   ├── linear_algebra_pipeline/
│   ├── polynomial/
│   ├── reporting/
│   └── visualization/
├── tests/
│   ├── linear_algebra_pipeline/
│   ├── linear_algebra_transformations/
│   └── visualization/
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Installation

Development environment: Python 3.13 or compatible.

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Rashmith77/codes.git mathematical-computing-lab
cd mathematical-computing-lab
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Analysis Pipelines

### Quadratic equation solver

```bash
python -m src.polynomial.run_quadratic_analysis
```

### Higher-degree polynomial analysis

```bash
python -m src.polynomial.run_polynomial_analysis
```

## Running Tests

Run the complete test suite:

```bash
python -m pytest -q
```

Run tests with detailed output:

```bash
python -m pytest -v
```

**Latest verified test result: 1,195 passed.**

This result records the successful test run completed during the current development cycle.

## Generated Outputs

The computational pipelines can generate:

- `results/figures/` — PNG scientific figures.
- `results/html/` — Interactive Plotly visualizations.
- `results/reports/` — HTML analysis reports.
- `results/tables/` — Tabular outputs where applicable.
- `data/processed/` — JSON and CSV numerical results.
- `data/raw/polynomial_runs/` — Run-specific inputs, metadata, and archived outputs.
- `logs/` — Execution logs.

Runtime data, archives, and logs may be generated locally and are subject to the repository's Git ignore rules.

## Documentation

### Central theory index

- [Theory Index](docs/theory.md)

### Module 01 — Linear Algebra

**Theory**

- [Matrix Operations and Vector Spaces](docs/theory/linear_algebra/matrix_operations_and_vector_spaces.md)
- [Matrix Properties](docs/theory/linear_algebra/matrix_properties.md)
- [Matrix Decompositions](docs/theory/linear_algebra/matrix_decompositions.md)
- [Linear Systems](docs/theory/linear_algebra/linear_systems.md)
- [Eigenvalues and Eigenspaces](docs/theory/linear_algebra/eigenvalues_and_eigenspaces.md)
- [Diagonalization](docs/theory/linear_algebra/diagonalization.md)
- [Linear Transformations](docs/theory/linear_algebra/linear_transformations.md)
- [Matrix Functions](docs/theory/linear_algebra/matrix_functions.md)
- [Numerical Analysis](docs/theory/linear_algebra/numerical_analysis.md)

**Algorithms and methodology**

- [Linear Algebra Algorithms](docs/algorithms/linear_algebra/)
- [Linear Algebra Methodology](docs/methodology/linear_algebra/)

### Module 02 — Quadratic Equations

- [Theory](docs/theory/quadratic_equations.md)
- [Algorithm](docs/algorithms/quadratic_solver_algorithm.md)
- [Methodology](docs/methodology/quadratic_solver_methodology.md)
- [Results](docs/methodology/quadratic_solver_results.md)

### Module 03 — Higher-Degree Polynomial Equations

- [Theory](docs/theory/general_polynomial_equations.md)
- [Algorithm](docs/algorithms/general_polynomial_algorithm.md)
- [Methodology](docs/methodology/general_polynomial_methodology.md)
- [Results](docs/methodology/general_polynomial_results.md)

## Development Philosophy

1. Mathematical correctness.
2. Numerical reliability.
3. Readable and reusable code.
4. Input validation and error handling.
5. Automated testing.
6. Reproducibility.
7. Scientific interpretation.
8. Verification and traceability of computational results.

## Complete Learning and Development Roadmap

The laboratory is being developed progressively across the following areas:

1. Matrix Operations and Linear Algebra.
2. Polynomial Equation Solver.
3. Higher-Degree Polynomial Equations.
4. Numerical Root-Finding Methods.
5. Systems of Linear Equations.
6. Eigenvalues and Eigenvectors.
7. Differential Equations.
8. Fourier and Laplace Transforms.
9. Numerical Integration and Differentiation.
10. Computational Physics Applications.

Each module is intended to include:

- Mathematical theory and derivations.
- Algorithm design and pseudocode.
- Reusable, documented Python implementation.
- Input validation and error handling.
- Automated tests and numerical verification.
- Raw and processed data where applicable.
- Scientific figures and interactive visualizations.
- Automatically generated analysis reports.
- Results, interpretation, and limitations.

We develop, test, document, and publish each module systematically.

---

An ongoing mathematical and scientific-computing laboratory.
