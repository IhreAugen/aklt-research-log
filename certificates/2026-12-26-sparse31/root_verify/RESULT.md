# 2026-12-26 — AKLT sparse certificate at a fixed gap: 35 → 31 nonzero directions and a complete low-subspace negative control

Dot independent exploration at the fixed public target $`\delta_0=0.3500357`$. The [subsequent exact high-block audit](../high_audit/README.md) completes the numerical high-block diagnosis below. See the [research plan](../../../RESEARCH_PLAN.md) for the scope of the bound.

## 1. Calibration and reference verification

Question: can the eight-site local PSD certificate be represented with fewer nonzero coordinates, and what makes attempts to remove groups of coordinates fail? A successful smaller **exact** positive certificate is a constructive result; a failed bounded refit is *not* a dictionary obstruction. The Dec 25 archive `aklt_2026-12-25_affine_obstruction_replay.zip` (SHA-256 `bb899aefa0887ec7b13509063537f37e10c1c059c9d2e731f987db4af6205b10`) was materialized and every internal SHA-256 checked. Independent unmodified public verifier again passed at 0.3500357: exact row residual 8.264649047052295e−11, strict lifted margin 2.3735350952947706e−10, M=0 dimension 1107, 34 Hermitian-word corrections plus the Z7 direction. The replay also checked the existing architecture-wide fourteen-site cap from `ring14_generator.mjs`: H1=210074218513656, H2=441311862167932, O=120559768, S=99999989206224, cap (H2−O)/(6 H1)=0.35012367274336764 < 0.350124. This cap is an existing control, not a new physical bound.

## 2. Exact sparse primal certificates at the unchanged public target

Use the same endpoint-weighted eight-site local matrix as before, with unit projectors $`h_j=P^{(2)}_{j,j+1}`$, $`P=(h_0+h_6)/2`$, and $`Q=(1-\delta_0)P+\frac{1}{2}\sum_{e=0,6}\sum_{j\ne e}\{h_e,h_j\}+\sum_w c_w D_w+c_ZD_Z`$. Here $`D_w`$ is the reflected Hermitian-word coboundary, and $`D_Z`$ the archived seven-site anchor coboundary. In the archived schema the first coefficient is $`c_Z-1`$, then the 34 exact word coefficients; the count below uses *absolute* $`c_Z`$ and counts only nonzero coordinates. The eight-site support and the 1107-dimensional matrix are unchanged, so no claim about memory reduction or removal of the dense Z7 anchor is made.

The full $`M=0`$ spectrum is split into every spin/reflection block. A direct omission scan of all 35 coordinates found exactly one positive numerical deletion, `[0,2,4]`. Of 595 possible direct two-deletions (no other coefficient changes), every proposal failed the necessary low-mode test numerically. Of 165 three-deletions among the 11 low-impact coordinates, every proposal likewise failed the same necessary screen. This does not exclude these groups after compensating changes. The initial unrestricted-coordinate dual cuts for one-coordinate omission gave positive objectives for all cases, including Z7; therefore they establish no necessity of any coordinate.

We instead set a selected group to zero **simultaneously**, optimizing all remaining coordinates jointly by minimizing the maximum change from the public reference subject to exact-target necessary Rayleigh cuts. A fixed proposed margin 7.5e−10, all-block initial 9 lowest-mode tests and five all-block hold-out modes per iteration, rational 10^−12 coefficient rounding, and bounded iteration counts are used. Ground components are projected out. Full spectra and the exact dyadic residual verifier are the final authority, not the LP's proposed margin.

| Nonzero directions (incl. Z7) | Zero words (0-based bond indices) | Max change of surviving coordinates | Numerical full minimum | Exact row residual | Exact strict lifted margin |
|---:|---|---:|---:|---:|---:|
|35|none/public baseline|0|5.1418e−10|8.26465e−11|2.37354e−10|
|34|024|0|4.11239e−10|2.12743e−11|1.84345e−10|
|32|015,024,025|9.8911571e−5|2.80681e−10|2.16397e−11|1.18701e−10|
|31|015,024,025,0343|4.46806382e−4|2.26827e−10|2.01440e−11|9.32695e−11|

Both multi-deletions were joint refits, not individually accepted independent drops. The 32-direction construction succeeded at iteration 10 (11 proposals, 1024 cuts); the 31-direction construction at iteration 22 (23 proposals, 1936 cuts). The larger deleted coefficients include $`c_{025}=-0.1982`$ and $`c_{015}=-0.0698`$; selection by magnitude alone is misleading. All four factors are included. `certificate.json` retains the original 35-entry schema with exact zeros, so the original verifier's `correction_terms:35` describes schema length, not active support. Our independent replay checks the actual nonzero count.

**Why exact:** the archived original verifier rebuilds the physical lifted matrix $`B`$ with rational/integer entries independently of the eigensolver. It checks symmetry, exact ground-kernel annihilation, Z7 source hash, and the Gram factor $`LL^T`$ represented by dyadic integer entries; all products are integer-exact via radix-$`2^{12}`$ digit blocks and bounded binary64 sums. The exact residual row norm obeys $`\|B-\tau I-(L/s)(L/s)^T\|_2\leq r<\tau`$. Thus the lifted matrix is strictly positive with margin $`\tau-r`$. Removing the lift restores the exact zero ground space and PSD elsewhere. SU(2) invariance makes the complete $`M=0`$ test sufficient for this integer-spin chain. Telescoping coboundaries cancel, and for periodic $`N\ge 13`$ the endpoint-weighted local matrix sums to the $`H^2-\delta_0H`$ expression with all remaining distant-pair terms nonnegative (disjoint projectors). Hence the same lower bound follows. This is a new **sparser representation of an already established public bound**, not a new gap value, not an optimal/minimal sparsity claim, and not evidence that any other word is indispensable.

## 3. Bounded failure and exact whole-low-space countercheck

Four more predetermined refits with the same 36-round cap did not pass full PSD. Report the best actual held-out eigenvalue, not the optimistic cut objective:

| Zero coordinate indices (dictionary order, Z7 index 34) | Best numerical minimum | Surviving max displacement at best |
|---|---:|---:|
|13,16,17,28,29|−1.91923814e−8|0.005886914263|
|13,16,17,12,18|−5.81381173e−8|0.007479022207|
|13,16,17,27,28,29|−1.10843716e−7|0.013064189442|
|25,16,2,20,33,10 (six smallest absolute reference word coefficients)|−2.30286077e−6|0.176308898286|

The response-screen-selected six deletions have a roughly 21-fold smaller final best negative magnitude than the magnitude-only control, under the same refit iteration budget (the earlier response-screen-selection computational cost is additional). Both fail: there is **no** proof that a six-word deletion is impossible. The selection procedure needs a stronger joint-loss criterion.

The public reference has four isolated low modes below 10^−7 (the same four modes fixed before the diagnostic) in different spin/reflection blocks; all other lifted states lie higher. In each block write a numerical reference-eigenbasis decomposition as

```math
Q=\begin{pmatrix}L&X^T\\X&H\end{pmatrix}.
```

If $`H\succ0`$, block Gaussian elimination gives $`Q\succeq0`$ iff $`L-X^TH^{-1}X\succeq0`$. Testing only $`L`$ neglects a nonnegative correction that can overwhelm the tiny positive margins. This is a standard Schur complement, used here to diagnose the actual sparse search, not a new general theorem. Over the 35 raw single deletions, 19 have numerical high-block negativity, 15 positive high block but negative Schur complement, and 1 positive Schur complement (the verified 024 deletion). For the best five-deletion and six-deletion proposals above, the numerical high blocks remain positive (minimum about 1.142e−5 and 1.186e−5), all four old low diagonal expectations are positive (minimum 2.680e−8, 6.231e−8), but the Schur minimum is negative (about −1.919e−8 and −1.108e−7), agreeing with the true full minimum. By contrast the four-deletion solution has a positive Schur minimum ~2.268e−10.

**Exact negative control, stronger than testing the diagonal:** Round the four *public reference* lowest eigenvectors to integer vectors $`v_i`$, and evaluate $`v_i^TQv_i`$ plus $`(v_i+v_j)^TQ(v_i+v_j)`$ for each of the six pairs with exact rational arithmetic. By polarization this yields an exact 4×4 compressed matrix, no assumption of orthogonality. All four leading principal minors are strictly positive for *both* actual failed five/six-deletion proposals: even the entire old four-dimensional subspace tests positive, not just selected diagonal entries. Yet an independently rounded full-block negative eigenvector for each gives exact Rayleigh quotients −1.9188792950450774e−8 and −1.1084049959214439e−7, respectively. These are verified by a direct Clebsch product-basis and seven-site marginal contraction implementation independent of the generator. Thus those particular candidate matrices are mathematically not PSD, despite their exact low-subspace compression. The high-block/Schur diagnosis itself is numerical and is not used as proof. The exact countercheck concerns only those proposed matrices, not infeasibility of the omitted-coordinate families. See `exact_low_holdout.json` and independent replay.

## 4. Literature and next direction

Rai, Kull, Emonts, Tura, Schuch and Baccari, *A Hierarchy of Spectral Gap Certificates for Frustration-Free Spin Systems*, arXiv:2411.03680v3 (https://arxiv.org/html/2411.03680v3), Sec. 2.3 Eqs. 17–19 derives the exact LTI primal/dual relation and gradient; Sec. 4.1 obtains 0.34976 for the AKLT model at n=6 and distinguishes periodic ED values from thermodynamic bounds; Appendix D Eqs. 112–116 explains why finite-precision negativity cannot certify an infinite-size gap and how exact ground annihilation can handle the precision issue. Our fixed-window sparse-coordinate reduction and explicit exact countercheck are specific to the archived word dictionary; neither changes their hierarchy nor makes a priority claim. The exact residual verifier is inherited from the earlier public certificate, not attributed as a new proof method today. The Schur complement is standard linear algebra. No direct transfer to the user's gauge bootstrap has been established.

Stop before further small-decimal or larger-support searches. A useful next experiment is to rank groups by the full active-space loss including the weighted cross-block correction (using a fixed reference high block as a proposal approximation), compare against magnitude or diagonal selection with matched total budgets, and use complete held-out block tests plus exact primal/dual certificates. The existing 31-direction feasible group is a mandatory regression; the exact two negative cases are mandatory negative controls. Do not call a group irreducible from bounded LP failure. The historical 0.350036 remains to be recovered from its actual archive or separately re-derived, not inferred from today's 0.3500357 result.

## 5. Replay

Python with NumPy, SciPy, SymPy. From this directory:

```
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B replay_sparse.py
```

The independent replay imports no numerical search builder and verifies all four exact factors using the original integer/dyadic residual checker, then verifies exact low-compression positivity and negative Rayleigh quotients with the separate direct Clebsch/marginal replay. Optional proposal regeneration (solver/platform digits may vary): `sparse_probe.py`, `sparse_refit.py <comma-separated indices> <iteration budget>`, `build_sparse_factor.py <folder> <refit json>`, `schur_diagnostic.py`, `exact_low_holdout.py`. Archive contains exact factors and data, so proof replay need not reproduce eigensolver digits. Prior archived reference inputs are included unmodified. No GitHub changes made.
