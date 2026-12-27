# Linear Transformations: Mathematical Theory

## 1. Introduction

A linear transformation maps vectors from one vector space to another while preserving vector addition and scalar multiplication.

Let V and W be vector spaces over the same field. A mapping

\[
T:V\rightarrow W
\]

is linear if

\[
T(u+v)=T(u)+T(v)
\]

and

\[
T(cv)=cT(v).
\]

In finite-dimensional vector spaces, a linear transformation can be represented by a matrix after choosing bases.

This chapter develops the mathematical foundations of vector transformations, coordinate changes, similarity transformations, unitary transformations, rotations, reflections, scaling and quadratic forms.

## 2. Matrix Representation of a Linear Transformation

Let

\[
T:\mathbb{R}^n\rightarrow\mathbb{R}^m.
\]

In chosen bases, the transformation can be represented by an \(m\times n\) matrix M:

\[
\boxed{v'=Mv}.
\]

Here:
- v is the input coordinate vector.
- M is the transformation matrix.
- v' is the output coordinate vector.

The matrix need not be square. A transformation may map between spaces of different dimensions.

### 2.1 Example

Consider

\[
M=
\begin{pmatrix}
2&0\\
0&3
\end{pmatrix},
\qquad
v=
\begin{pmatrix}
1\\
2
\end{pmatrix}.
\]

Then

\[
Mv=
\begin{pmatrix}
2\\
6
\end{pmatrix}.
\]

The first coordinate is stretched by a factor of two and the second by a factor of three.

### 2.2 Norm Preservation

A general linear transformation does not preserve vector length.

For a real vector,

\[
\|v\|_2=\sqrt{v^Tv}.
\]

A transformation preserves the Euclidean norm for every vector if its matrix is orthogonal:

\[
M^TM=I.
\]

For complex vectors, the corresponding condition is unitarity:

\[
M^\dagger M=I.
\]

The repository reports whether the input and output vector norms are numerically close. This is a diagnostic for the particular vector, not a proof that the transformation preserves every vector norm.

## 3. Active and Passive Transformations

One of the most important distinctions in linear algebra is the difference between changing a vector and changing its coordinate representation.

### 3.1 Active Transformation

An active transformation changes the vector while keeping the coordinate basis fixed:

\[
\boxed{v'=Mv}.
\]

For example, rotating a physical vector in a fixed coordinate system is an active transformation.

The repository implements this operation through:

`apply_linear_transformation(matrix, vector)`.

The function supports rectangular matrices.

### 3.2 Passive Coordinate Transformation

A passive transformation changes the coordinate basis while representing the same geometric vector.

Suppose the columns of P are the new basis vectors expressed in the old basis.

Then

\[
v_{\mathrm{old}}=Pv_{\mathrm{new}}.
\]

Consequently,

\[
\boxed{
v_{\mathrm{new}}=P^{-1}v_{\mathrm{old}}
}.
\]

Numerically, the implementation solves

\[
Pv_{\mathrm{new}}=v_{\mathrm{old}}
\]

instead of explicitly calculating \(P^{-1}\).

This is more appropriate numerically than forming an inverse and multiplying it by the vector.

The repository implements this operation through:

`change_vector_coordinates(vector, basis_matrix)`.

### 3.3 Reverse Coordinate Transformation

Starting with new-basis coordinates,

\[
v_{\mathrm{new}},
\]

the corresponding old-basis coordinates are

\[
\boxed{
v_{\mathrm{old}}=Pv_{\mathrm{new}}
}.
\]

The repository implements this operation through:

`transform_vector_basis(vector, basis_matrix)`.

### 3.4 Geometric Meaning

The geometric vector does not change during a passive coordinate transformation. Only its numerical components change.

The distinction is essential in:
- Classical mechanics.
- Tensor analysis.
- Electromagnetism.
- General relativity.
- Quantum mechanics.
- Computational geometry.

## 4. Change-of-Basis Matrices

A basis matrix P is formed by placing the new basis vectors in its columns:

\[
P=
\begin{pmatrix}
|&|&&|\\
p_1&p_2&\cdots&p_n\\
|&|&&|
\end{pmatrix}.
\]

The new basis must be linearly independent.

Therefore, P must be invertible.

For numerical computation, mathematical invertibility alone is not sufficient. A nearly singular basis matrix can produce highly sensitive coordinate transformations.

### 4.1 Singular Values

Let the singular values of P be

\[
\sigma_1\geq\sigma_2\geq\cdots\geq\sigma_n\geq0.
\]

The spectral condition number for an invertible matrix is

\[
\boxed{
\kappa_2(P)=\frac{\sigma_1}{\sigma_n}
}.
\]

A large condition number indicates sensitivity to perturbations.

### 4.2 Repository Validation

The implementation calculates singular values and uses the relative smallest singular value:

\[
r=\frac{\sigma_n}{\sigma_1}.
\]

Its default tolerance is

\[
\tau=100n\epsilon_{\mathrm{mach}}.
\]

It rejects the basis matrix if

\[
r\leq\tau.
\]

A user-provided tolerance can change this numerical acceptance threshold.

This check identifies matrices that are singular or numerically ill-conditioned at the selected tolerance.

It does not claim that every mathematically invertible matrix is numerically suitable.

## 5. Similarity Transformations

### 5.1 Definition

A similarity transformation changes the matrix representation of a linear operator under a change of basis.

For an invertible basis matrix P,

\[
\boxed{
A_{\mathrm{new}}=P^{-1}A_{\mathrm{old}}P
}.
\]

The original and transformed matrices represent the same linear operator in different bases.

### 5.2 Derivation

The original operator acts on old coordinates:

\[
v_{\mathrm{old}}'=A_{\mathrm{old}}v_{\mathrm{old}}.
\]

The coordinate relations are

\[
v_{\mathrm{old}}=Pv_{\mathrm{new}}
\]

and

\[
v_{\mathrm{new}}'=P^{-1}v_{\mathrm{old}}'.
\]

Substituting,

\[
v_{\mathrm{new}}'
=P^{-1}A_{\mathrm{old}}Pv_{\mathrm{new}}.
\]

Therefore,

\[
A_{\mathrm{new}}=P^{-1}A_{\mathrm{old}}P.
\]

### 5.3 Similarity Invariants

Similar matrices have the same characteristic polynomial:

\[
\det(\lambda I-A_{\mathrm{new}})
=
\det(\lambda I-A_{\mathrm{old}}).
\]

Consequently, they have the same eigenvalues, including algebraic multiplicities.

They also have the same:
- Trace.
- Determinant.
- Rank.
- Characteristic polynomial.
- Minimal polynomial.

The matrix entries and eigenvectors expressed in coordinates may change.

### 5.4 Numerical Implementation

The repository calculates

\[
A_{\mathrm{old}}P
\]

and solves

\[
PA_{\mathrm{new}}=A_{\mathrm{old}}P.
\]

It uses `numpy.linalg.solve` rather than explicitly forming \(P^{-1}\).

It then checks the defining relation by evaluating

\[
PA_{\mathrm{new}}-A_{\mathrm{old}}P.
\]

The implementation also reports the basis condition number, trace and determinant before and after transformation.

The function is:

`similarity_transform(matrix, basis_matrix)`.

## 6. Unitary Transformations

### 6.1 Definition

A complex square matrix U is unitary if

\[
\boxed{U^\dagger U=UU^\dagger=I}.
\]

For real matrices, unitarity reduces to orthogonality:

\[
U^TU=I.
\]

A unitary matrix preserves inner products:

\[
\langle Uu,Uv\rangle
=
\langle u,v\rangle.
\]

It consequently preserves vector norms:

\[
\|Uv\|_2=\|v\|_2.
\]

### 6.2 Quantum-State Transformation

A quantum state vector transforms as

\[
\boxed{
|\psi'\rangle=U|\psi\rangle
}.
\]

Its norm is preserved:

\[
\langle\psi'|\psi'\rangle
=
\langle\psi|U^\dagger U|\psi\rangle
=
\langle\psi|\psi\rangle.
\]

Therefore, a normalized state remains normalized.

The repository implements this operation through:

`transform_quantum_state(unitary_matrix, state_vector)`.

It validates unitarity and reports the original norm, transformed norm and norm error.

### 6.3 Operator Transformation

An operator may be transformed using

\[
\boxed{
A_{\mathrm{new}}=U^\dagger A_{\mathrm{old}}U
}.
\]

This is a unitary similarity transformation because

\[
U^{-1}=U^\dagger.
\]

It preserves eigenvalues, trace, determinant and Hermiticity.

The inverse relation is

\[
A_{\mathrm{old}}=UA_{\mathrm{new}}U^\dagger.
\]

The repository implements this separately through:

`unitary_operator_transform(operator, unitary_matrix)`.

### 6.4 State and Operator Transformations Are Different

The state transformation is

\[
|\psi'\rangle=U|\psi\rangle.
\]

The operator transformation is

\[
A'=U^\dagger AU.
\]

These are not interchangeable operations.

They are separately implemented to make the mathematical meaning explicit.

## 7. Rotations

Rotations preserve Euclidean lengths, angles and orientation.

A proper rotation matrix R satisfies

\[
R^TR=I
\]

and

\[
\det(R)=+1.
\]

The repository constructs counterclockwise rotations in two dimensions and right-handed rotations about coordinate axes in three dimensions.

### 7.1 Two-Dimensional Rotation

For an angle \(\theta\) in radians,

\[
\boxed{
R(\theta)=
\begin{pmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{pmatrix}
}.
\]

Applied to

\[
v=
\begin{pmatrix}
x\\y
\end{pmatrix},
\]

the rotated vector is

\[
v'=R(\theta)v.
\]

Thus,

\[
x'=x\cos\theta-y\sin\theta,
\]

\[
y'=x\sin\theta+y\cos\theta.
\]

### 7.2 Three-Dimensional Rotation About the x-Axis

\[
R_x(\theta)=
\begin{pmatrix}
1&0&0\\
0&\cos\theta&-\sin\theta\\
0&\sin\theta&\cos\theta
\end{pmatrix}.
\]

### 7.3 Three-Dimensional Rotation About the y-Axis

\[
R_y(\theta)=
\begin{pmatrix}
\cos\theta&0&\sin\theta\\
0&1&0\\
-\sin\theta&0&\cos\theta
\end{pmatrix}.
\]

### 7.4 Three-Dimensional Rotation About the z-Axis

\[
R_z(\theta)=
\begin{pmatrix}
\cos\theta&-\sin\theta&0\\
\sin\theta&\cos\theta&0\\
0&0&1
\end{pmatrix}.
\]

The repository provides:

- `rotation_matrix_2d(angle)`
- `rotation_matrix_3d(angle, axis="z")`

Angles are measured in radians. The three-dimensional axis must be x, y or z.

Boolean and non-finite angles are rejected.

## 8. Householder Reflections

### 8.1 Geometric Definition

A reflection across a hyperplane reverses the component of a vector normal to that hyperplane while leaving its tangential component unchanged.

Let n be a nonzero real normal vector.

The hyperplane through the origin is

\[
n^Tx=0.
\]

### 8.2 Derivation

Decompose a vector v into normal and tangential components:

\[
v=v_\parallel+v_\perp.
\]

The normal component is

\[
v_\perp=
\frac{n^Tv}{n^Tn}n.
\]

A reflection reverses this component:

\[
v'=v_\parallel-v_\perp.
\]

Since

\[
v_\parallel=v-v_\perp,
\]

we obtain

\[
v'=v-2v_\perp.
\]

Substituting,

\[
v'=v-\frac{2nn^T}{n^Tn}v.
\]

Therefore, the reflection matrix is

\[
\boxed{
H=I-\frac{2nn^T}{n^Tn}
}.
\]

### 8.3 Properties

For a real nonzero n,

\[
H^T=H,
\]

\[
H^TH=I,
\]

and

\[
H^2=I.
\]

Thus H is symmetric, orthogonal and involutory.

Its eigenvalue in the normal direction is -1. Its eigenvalues in directions tangent to the reflecting hyperplane are +1.

For an n-dimensional reflection across a hyperplane through the origin,

\[
\det(H)=-1.
\]

### 8.4 Repository Implementation

The repository:
- Validates the normal vector.
- Rejects complex normals.
- Rejects a zero normal.
- Scales the normal before constructing its outer product.
- Constructs the Householder matrix.
- Applies the matrix to a real vector when requested.

The functions are:

- `householder_reflection(normal)`
- `reflect_vector(vector, normal)`

The geometric reflection implementation currently supports real vectors and real normals.

## 9. Scaling Transformations

Scaling changes vector magnitudes along one or more coordinate axes.

### 9.1 Uniform Scaling

For a scalar s,

\[
\boxed{S=sI}.
\]

The transformation is

\[
v'=Sv=sv.
\]

If \(|s|>1\), magnitudes increase. If \(0<|s|<1\), magnitudes decrease.

A negative s also reverses vector direction.

A zero scale maps every vector to the zero vector.

### 9.2 Non-Uniform Scaling

For independent coordinate scaling factors,

\[
s_1,s_2,\ldots,s_n,
\]

the scaling matrix is

\[
\boxed{
S=
\begin{pmatrix}
s_1&0&\cdots&0\\
0&s_2&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&s_n
\end{pmatrix}
}.
\]

The transformed coordinates are

\[
x_i'=s_ix_i.
\]

### 9.3 Repository Implementation

`scaling_matrix(scale, dimension=None)` constructs a uniform or non-uniform scaling matrix.

For a scalar scale, the dimension must be supplied.

For a vector of scales, the vector length determines the dimension. If an explicit dimension is supplied, it must agree with that length.

`scale_vector(vector, scale)` applies the resulting matrix to the vector.

The implementation accepts finite real scales, including zero and negative values, but rejects Boolean and non-finite scales.

## 10. Quadratic and Hermitian Forms

### 10.1 Quadratic Form

A real quadratic form is

\[
\boxed{q(x)=x^TAx}.
\]

For complex vectors, the corresponding Hermitian form is

\[
\boxed{q(x)=x^\dagger Ax}.
\]

If A is Hermitian, this expression is real.

### 10.2 Change of Coordinates

Suppose the coordinate relation is

\[
x_{\mathrm{old}}=Px_{\mathrm{new}}.
\]

Then

\[
q(x_{\mathrm{old}})
=x_{\mathrm{old}}^\dagger A_{\mathrm{old}}x_{\mathrm{old}}.
\]

Substituting,

\[
q(x_{\mathrm{new}})
=
(Px_{\mathrm{new}})^\dagger
A_{\mathrm{old}}
(Px_{\mathrm{new}}).
\]

Using

\[
(Px)^\dagger=x^\dagger P^\dagger,
\]

we obtain

\[
q(x_{\mathrm{new}})
=
x_{\mathrm{new}}^\dagger
P^\dagger A_{\mathrm{old}}P
x_{\mathrm{new}}.
\]

Therefore,

\[
\boxed{
A_{\mathrm{new}}=P^\dagger A_{\mathrm{old}}P
}.
\]

This is a congruence transformation.

### 10.3 Congruence Versus Similarity

Similarity:

\[
A_{\mathrm{new}}=P^{-1}AP.
\]

Congruence:

\[
A_{\mathrm{new}}=P^\dagger AP.
\]

They represent different mathematical operations.

Similarity describes a change in the matrix representation of a linear operator.

Congruence describes the corresponding change in the matrix representation of a quadratic or Hermitian form.

In general, congruence does not preserve eigenvalues, trace or determinant.

For invertible P, it does preserve the inertia of a Hermitian form: the numbers of positive, negative and zero eigenvalues.

### 10.4 Repository Implementation

The function

`transform_quadratic_form(matrix, basis_matrix)`

validates the form matrix and the invertible basis matrix, checks their dimensions and calculates

\[
P^\dagger AP.
\]

It also reports the basis condition number and tolerance.

The function does not itself enforce Hermiticity of A. It can transform a general square form matrix as well.

## 11. Numerical Stability and Conditioning

Transformation algorithms can amplify floating-point errors.

### 11.1 Basis Conditioning

The condition number of P indicates sensitivity in solving

\[
Px=b.
\]

A large condition number means small perturbations can produce large changes in the computed coordinates.

The repository checks numerical invertibility using singular values before performing basis changes.

### 11.2 Linear Solves Instead of Explicit Inverses

For similarity transformations,

\[
A_{\mathrm{new}}=P^{-1}AP
\]

is evaluated by solving

\[
PA_{\mathrm{new}}=AP.
\]

Likewise, passive coordinate changes solve

\[
Pv_{\mathrm{new}}=v_{\mathrm{old}}.
\]

This avoids explicitly constructing the inverse.

### 11.3 Numerical Verification

The repository provides:
- Reconstruction residuals.
- Normalized reconstruction residuals where implemented.
- Basis condition numbers.
- State norm errors.
- Vector norm comparisons.
- Similarity trace and determinant diagnostics.

A small residual is useful evidence of numerical consistency, but does not alone establish good conditioning.

## 12. Repository API

### Vector transformations

- `apply_linear_transformation(matrix, vector)`
- `change_vector_coordinates(vector, basis_matrix, tolerance=None)`
- `transform_vector_basis(vector, basis_matrix, tolerance=None)`

### Similarity transformation

- `similarity_transform(matrix, basis_matrix, tolerance=None)`

### Unitary transformations

- `transform_quantum_state(unitary_matrix, state_vector, tolerance=None)`
- `unitary_operator_transform(operator, unitary_matrix, tolerance=None)`

### Rotations

- `rotation_matrix_2d(angle)`
- `rotation_matrix_3d(angle, axis="z")`

### Reflections

- `householder_reflection(normal)`
- `reflect_vector(vector, normal)`

### Scaling

- `scaling_matrix(scale, dimension=None)`
- `scale_vector(vector, scale)`

### Quadratic forms

- `transform_quadratic_form(matrix, basis_matrix, tolerance=None)`

## 13. Summary

Linear transformations provide the matrix language for changing vectors and operators.

The most important distinctions are:

- Active transformations change vectors.
- Passive transformations change coordinate descriptions.
- Similarity transforms change operator representations.
- Unitary transformations preserve inner products.
- Rotations preserve lengths and orientation.
- Householder reflections reverse one normal component.
- Scaling changes coordinate magnitudes.
- Congruence transforms quadratic and Hermitian forms.

These ideas are central to classical mechanics, geometry, numerical computation and quantum mechanics.
