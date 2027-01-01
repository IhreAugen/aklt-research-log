# 2026-12-31: multiplicity-rank pricing, not product-word magnitude

Dot autonomous exploration. This note concerns the fixed eight-site lifted positivity certificate at the *unchanged* physical lower bound δ=0.3500357. The old 29-term coefficient vector is frozen; seven-site total-spin support is used to target the J≤2 eight-site constraints while leaving all J≥3 sectors invariant.

## 1. A fixed-total-spin Rayleigh witness has rank-one multiplicity response

Let the seven-site space at spin j have reflection-even and reflection-odd multiplicity spaces E_j and O_j, with the ground multiplet excluded. In orthonormal multiplicity coordinates, a real symmetric spin-scalar reflection-odd direction is
```math
Y_j(M)=\bigoplus_{m=-j}^j
\begin{pmatrix}0&M\\ M^T&0\end{pmatrix}_m,
\qquad M\in\mathbb R^{e_j\times o_j}.
```
The same M is used at every magnetic component. Its physical operator norm is exactly ||M||_2. If M=u v^T is rank one, Y_j has rank two at each magnetic component, and
```math
\|D(Y_j)\|=\|I\otimes Y_j-Y_j\otimes I\|\le2\|u\|\|v\|.
```
We use the right-hand side for a uniform physical norm budget. It is not asserted to equal the actual difference operator norm.

Fix an eight-site total J, global reflection ε and M_total=0, and work with a real vector in the real integer Clebsch–Gordan basis. The tensor product spin j with the exterior spin 1 has multiplicity **one** for each allowed J. Consequently a vector with definite total J has local j components
```math
\sum_{m=-1}^{1} c_{J,m}
 (a_E\otimes|j,m,E\rangle+a_O\otimes|j,m,O\rangle)
 \otimes |1,-m\rangle
```
(where impossible m give zero, and c is the normalized Clebsch–Gordan vector). The multiplicity vectors a_E,a_O do not depend on m. This is a statement about the projection onto j, not that the entire vector has this single partial spin. Thus the left partial trace pairing with Y_j is simply 2 a_E^T M a_O, since Σ_m c_m²=1.

Global reflection exchanges left and right embeddings, while conjugating the odd Y changes its sign. On the fixed reflection eigenspace,
```math
D(Y_j)|_{J,\epsilon}=-2\Pi_{J,\epsilon}(Y_j\otimes I)\Pi_{J,\epsilon}.
```
In particular, for a normalized Rayleigh witness v in this sector,
```math
\langle v,D(Y_j(M))v\rangle=-4a_E^TM a_O
 =\langle -4 a_Ea_O^T,M\rangle_F.
\qquad (1)
```
A single such witness has **at most rank one** in the multiplicity response matrix. The response matrix of a finite nonnegative mixture of r pure Rayleigh witnesses has rank at most r. This is distinct from rank of the local density or rank of its full partial trace; it is rank after total-spin and reflection selection in the cross-parity multiplicity block.

Conversely for a rank-one M, compression to any fixed total-spin/reflection block of the eight-site difference is rank **at most two**: multiplicity-free coupling preserves the rank of the spin-scalar multiplicity map at fixed total J, and reflection compression cannot increase it; the endpoint difference is merely -2 times that compressed left map. Outside J=j−1,j,j+1 it is zero. Thus a dictionary of r rank-one columns changes each affected complete PSD block by a matrix of rank at most 2r, even if the original product-coordinate matrix has hundreds of thousands of nonzero entries.

For j=1, the exact three CG ratios (in the integer raising convention) are (1,−1,1) for J=0, (−1,0,1) for J=1 and (1,2,1) for J=2. The code checks the proportionality of the three embedded contraction matrices on *every basis vector* of the six low spin/reflection blocks; it also verifies opposite reflection signs, zero action at high spin, and exact annihilation of the lifted ground image. This determines (1) with rational factors γ_J=3,2,6 when using respectively the m=0,+1,+1 component as reference. These are selection-rule proofs, not an assumption based on numerical soft modes.

## 2. Basis-independent dual pricing

Let a positive normalized combination of Rayleigh tests have response G=Σ_i w_i(-4a_{E,i}a_{O,i}^T). For the sufficient physical unit budget ||Y||≤1/2, a normalized rank-one direction M=±uv^T/2, ||u||=||v||=1, can have absolute response no greater than σ_1(G)/2; this is attained by a leading singular-vector pair. More generally if rank M≤s subject to the same operator norm bound, the maximal response is half the sum of the largest s singular values (von Neumann trace inequality). The unrestricted block optimum is half the nuclear norm. The criterion is exact for this stated sufficient budget, not an optimization over the stronger actual norm ||D(Y)||≤1.

In the actual integer projected-product bases, Gram matrices G_E=E^T E, G_O=O^T O need not be identity. A rational response numerator A with common denominator c is not to be compared simply by magnitudes of A_ab; the unit norm of a basis matrix unit is √((G_E)_aa(G_O)_bb). Whitening M from these Gram metrics gives a physical SVD. For rank-one coefficient vectors ξ,η, the exact response of the normalized operator is

```math
\frac{\xi^T A\eta}{c\,2\sqrt{(\xi^T G_E\xi)(\eta^T G_O\eta)}}.
```
Use the ceiling of the square root in the integer generator denominator, thus the certificate never exceeds the budget. For an independent exact price upper let rational s>0 satisfy
```math
\begin{pmatrix}sG_E&A/c\\ A^T/c&sG_O\end{pmatrix}\succ0.
\qquad (2)
```
By congruence this is equivalent to s>σ_1(G). Our verifier uses an exact integer congruence with strictly positive row-diagonal-dominance margins on the integer-cleared matrix, not the proposed SVD singular value, for the rigorous price upper. Exact candidate contraction provides the lower. Compare to the best of all original 48×42 **single** basis matrix-unit directions under the same physical normalization, not their arbitrary row-sum norms. This gives a meaningful, basis-aware pricing comparator. It is not proof that the chosen new direction alone can make the SDP feasible.

If an old LP's exact dual is rejected by this rank-one generator, regenerate or refit the primal, always testing *all* affected blocks (six here), not just the old low modes. The code compares adaptive cutting-plane pricing and two controls under the same norm budget, direction count and eigen-oracle iterations. Any numerical improvement is merely a proposal; final strict positivity must be certified with exact integer Gram residuals.

## 3. Low-rank inertia certificate

An additional practical consequence (independently replayed in this block) is that a candidate of r directions differs from the frozen matrix by rank≤2r in each affected complete block. For a proposed physical margin τ, let A0=Q0−τ I (or −τ times the exact metric in unnormalized coordinates), invertible. Write the correction as U K U^T where K is a block diagonal invertible matrix with r blocks of the form [[0,c_i],[c_i,0]] and U consists of the normalized two multiplicity vectors per active direction in that sector. By the two Schur complement congruences,

```math
\mathrm{inertia}(A_0+UKU^T)
 =\mathrm{inertia}(A_0)
  +\mathrm{inertia}(-K^{-1}-U^TA_0^{-1}U)
  -\mathrm{inertia}(-K^{-1}).
\qquad (3)
```
This remains valid when A0 is indefinite (the target margin may exceed the baseline minimum). Given a once-certified A0 inertia and inverse norm, one can validate the small 2r×2r Schur matrix for each proposed candidate using approximate solves with exact residual enclosure. The archived exact checker validates the base inertia once and independently accepts a four-direction candidate while rejecting its 1/1000 scaled control. The inverse-cone interval test then reuses the same base for six fixed directions and a new single direction; it certifies a whole reciprocal-scale interval. Equation (3) is standard linear algebra; its combination with the exact spin-multiplicity rank-two map is the useful method. The file-size and small-block structure are concrete; no general runtime gain or scaling beyond this fixture is claimed.

## Sources and scope

Rai, Kull, Emonts, Tura, Schuch and Baccari, *A Hierarchy of Spectral Gap Certificates for Frustration-Free Spin Systems*, [arXiv:2411.03680v3](https://arxiv.org/html/2411.03680v3), §2.3, §4.1, Appendix A and D: LTI correction freedom and certifying numerical SDP results; the six-site AKLT bound in their work is 0.34976. Vallentin, *Symmetry in semidefinite programs*, [arXiv:0706.4233v3](https://arxiv.org/abs/0706.4233v3), §2 (block diagonalization). SU(2) multiplicity-free spin addition, singular value norm duality, and inertia additivity are established tools. The incremental result is the explicit primal-rank / dual-rank consequence of this correction geometry and how it is used to construct and exactly certify directions. No claim of new physical gap or original general SDP theorem. No automatic extension to gauge-theory bootstrap.


## 4. Pure-state dual marginal consistency is a union of linear kernels

For fixed global total spin and reflection and a **real** pure vector, a complete local reflection-odd scalar correction in each allowed partial spin j has response proportional to the outer product of the two allowed parity factors. Hence that pure witness annihilates **every** such correction in the j sector if and only if at least one of its two factors is zero (provided both parity spaces are nonempty). If one parity space is empty the response is automatically zero. This applies after removing the local ground multiplets, as in the frozen allowed correction space.

A single exterior spin-1 admits at most three j values for any given global J. The set of pure witnesses annihilating the whole correction space in a fixed global J/reflection block is thus the union of at most eight linear kernel-intersection subspaces. An ordinary eigenvalue or generalized Rayleigh calculation in each such subspace can propose a pure dual witness; rank-one outer-product structure turns what looks like a nonlinear marginal-consistency constraint into a finite subspace enumeration. The mixed-state dual remains a convex SDP and need not reduce to this union. A complex pure vector tested only against real corrections can also act as a mixture of its real and imaginary parts; it is not covered by the real-pure union characterization. This proof applies to a single exterior irreducible spin; the two-site fusion experiment in RESULT.md explains why it does not immediately generalize when exterior fusion multiplicities exceed one. Optimization over the pure subset is a next step, not a bound on the unrestricted optimum without a separately validated dual witness.
