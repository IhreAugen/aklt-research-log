# Dynamic high stability and exact inverse secant, Dec 28 first AKLT block

Dot independent research. The fixed-support AKLT certificate remains at the published 8-site 0.3500357, with 29 nonzero corrections. This block does not improve that AKLT bound or word count. Instead, it turns yesterday's non-transfer of coupling-aware ranking on a five-site two-species PVBS pilot into a diagnostic and an exact reduced-space certificate mechanism. No new claim about PVBS physics.

## Matched continuation on the six negative initial LP cases

The source is the already published 2026-12-27-schur29/heldout comparison (λ=(1,3/2,2), δ=3/50, fixed 5-site q and 12-word dictionary). Both algorithms start from the same saved negative coefficient vector, leave the same two words at zero, and have maximum 3 × 12 LP rounds, local ±0.02 trust box and global [-1,1], same full-spectrum accept test. The old scalar repair rescued two of six cases; this is retrospective development, NOT a prospectively held-out statistical comparison.

| Omitted indices | Old scalar repair | Direct local LP: min eigenvalue | Guarded multi-mode: min eigenvalue | Oracle calls direct/guarded |
|---|---|---:|---:|---:|
| 6,7 | passed | 0.0006777734 | 0.0006777734 | 2/2 |
| 0,6 | failed | 0.0000493886 | 0.0000087468 | 16/16 |
| 4,7 | passed | 0.0004625291 | 0.0004775596 | 3/3 |
| 4,6 | failed | 0.0003566965 | 0.0008097580 | 2/3 |
| 4,8 | high negative, inapplicable | 0.0004799197 | 0.0004799197 | 2/2 |
| 7,8 | high negative, inapplicable | 0.0005012682 | 0.0005012682 | 2/2 |

Both pass 6/6, 27 versus 28 full-spectrum calls. Three pairs produce identical rounded candidates; all nine unique new coefficient vectors have independently built and replayed integer dyadic factors, margin 4.3734e-6 to 4.0488e-4. Hence all eleven previously selected unique deletion pairs now have a strict 10-word certificate (five were initially positive; six rescued by continuation). The previous ranking advantage disappears under this continuation, so do not interpret the ranking outcomes as dictionary infeasibility. No demonstrated superiority of the guarded algorithm; its high/Schur sufficient model had NOT confirmed the accepted candidates before the full spectrum accepted them (all six model-pass flags false; guard alone passed four). Two high-negative cases did use multiple low directions within sectors, avoiding the previous algorithm's inapplicability, but the direct LP also succeeded. This is a useful negative control.

In a separate post-hoc fixed-anchor 25-round test requiring a positive guarded lower matrix, only three of six attain that sufficient bound, rather than the six strict exact primal passes. For one case the fixed relative high guard never passed at explored proposals; this does not declare the region infeasible. Actual adaptive per-sector relative high lower bounds recover positivity for three of six, while all exact numerical Schur complements are positive. This identifies conservative inverse bounding, not absence of a positive local q, as a bottleneck.

## Exact secant upper envelope for the inverse high block

Let Q be a real symmetric matrix on the physical/lifted local subspace, with a rational invertible change of basis to low/high blocks (not necessarily orthonormal):
```math
Q'=\begin{pmatrix}L&R^T\\R&H\end{pmatrix},\qquad H_0\succ0,\quad aH_0\preceq H\preceq bH_0,\quad 0<a\le b.
```
The standard constant upper bound H^-1 <= H0^-1/a can be highly conservative. Apply the secant bound to the reciprocal on [a,b]: for any t in this interval,
```math
\frac{a+b-t}{ab}-\frac1t=\frac{(t-a)(b-t)}{abt}\ge0.
```
With functional calculus for H0^-1/2 H H0^-1/2 and congruence, this gives a rational matrix bound (no square roots required in the final check):
```math
H^{-1}\preceq \left(\frac1a+\frac1b\right)H_0^{-1}
-\frac{1}{ab}H_0^{-1}HH_0^{-1}\preceq \frac1aH_0^{-1}.
```
Writing Z=H0^-1 R, the improved sufficient low certificate is
```math
S_1=L-\left(\frac1a+\frac1b\right)R^TZ+\frac1{ab}Z^THZ\preceq L-R^TH^{-1}R.
```
If H0, H-aH0, bH0-H and S1 are positive definite, Q is positive definite on the lifted full block. All are rational assertions. Unlike the previous frozen-high approximation, H varies in the last term and the high interval must itself be certified. This is a classical scalar convex secant inequality applied to a dynamic Schur certificate, not a new theorem about matrix functions.

More generally with T=I-H0^-1/2 H H0^-1/2/b, the truncated Neumann series has a positive upper remainder T^m/a; these inverse upper envelopes decrease with m. Numeric diagnostic with conservative estimated interval endpoints showed m=0 fails for three of the six accepted points, but m=1 already succeeds for all six. Then the actual rational proof was reconstructed:

- freeze the ORIGINAL failed anchor, and take its low eigenvectors below .003 in each of 21 sectors;
- round each to integer vectors scaled by 10^7, choose pivots, form an exact rational orthogonal complement using the nullspace equations; prove full rank through V^TV and exact orthogonality;
- independently reconstruct both lifted integer q matrices from the public model, choose rational a,b by a numerical estimate (guard margin 1%), then verify exact strict inequalities by integer fraction-free Bareiss leading-principal-minor signs; solve H0 Z=R exactly with rational arithmetic and assert the identity;
- verify S1 by exact leading principal minors, independently of the full dyadic Gram certificates. All 126 sectors across six candidates pass, including high-only sectors. Coarse S0 passed only 3/6; S1 passed 6/6. Rational low/projector data and all sign checks are archived; replay requires no eigensolver. No numerical estimate is used as an exact proof. The high blocks are small (at most 30-dimensional before low removal); no claim of resource efficiency at the 1107-dimensional AKLT block yet.

The implication Q'>0 follows from the standard Schur complement. In the exact lifted PVBS replay, independent original construction verifies known full kernel and all physical terms annihilate it; removing the exact artificial ground projector leaves the required q >= 0. The same 5-site local-to-global endpoint counting gives the existing strict periodic gap >0.06 for N>=7; no new open-chain bound or physical gap value.

## Literature and next research

Rai et al. [A Hierarchy of Spectral Gap Certificates for Frustration-Free Spin Systems, arXiv:2411.03680v3](https://arxiv.org/html/2411.03680v3#S4), section 4 and Appendix D explicitly distinguish finite-precision PSD and a strict LTI certificate, and demonstrate improvements for AKLT. We keep the same local architecture; the contribution here is the structural diagnosis, the exact rational low/high secant implementation, and replay on a small nontrivial test, not a new gap hierarchy. The local rational PVBS projectors and ground kernel follow the prior published December 27 reproduction of Bachmann–Nachtergaele [arXiv:1212.3718v3, section 2](https://arxiv.org/abs/1212.3718) and Bishop [arXiv:1705.04755v2](https://arxiv.org/abs/1705.04755); no claim to improve their general gaps. Secant convexity and Schur complement algebra are standard; the exact rational test is our direct derivation. Next test at fixed 8-site AKLT whether the same idea can reuse the existing high-subspace certificate or help select sparse directions; do not equate failure of a constrained guard with absence of a certificate.

## Prospectively fixed second model

See [new parameter result](newheldout/RESULT.md). Opposite-boundary leanings λ=(1,2/3,3/2), same window and target. Initial ranking outcome magnitude 3/6, diagonal 4/6, coupling 3/6; all six initial negatives are rescued by both matched continuations (51 full calls each). All 17 distinct ten-word factors and the 12-word baseline pass exact replay; no transfer of ranking or search advantage. The constant/first-order envelope independently certifies 2/6 and 5/6, respectively; the surviving insufficient case passes the full factor. Subsequent exact order 2–4 envelope diagnostics do not rescue it. This is the correct negative control for sufficiency, not an infeasibility statement.
