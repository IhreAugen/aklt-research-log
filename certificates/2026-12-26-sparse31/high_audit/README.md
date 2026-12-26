# AKLT high-block follow-up — 2026-12-26

A supplement to the [Dec 26 sparse31 exact replay](../root_verify/RESULT.md). The original input ZIP had SHA256 35f1375e37a36e7ac470d9361217e4a8101e45c46433eae9fec414704c6dcb28. No coefficient optimization and no change to the existing gap lower bound.

Let M denote the original candidate matrix at delta=0.3500357. G is the already validated two-column common ground kernel in M_z=0. Let v_i (i=1..4) be the same four integer low vectors used in the base package's exact_low_holdout.json. Define the exact physical low subspace L = span((I-P_G)v_i), and high subspace H = ker G^T intersect ker V^T. Here V has columns v_i, and P_G is the orthogonal projector onto G. The exact positive low compression from the base replay remains positive when projected away from G, since M G=0. It also establishes independence of the four projected vectors.

The exact augmented matrix Q = M + P_G/100 + sum_i (v_i v_i^T / ||v_i||^2)/10000 is certified by the original independent integer assembly and a new rounded dyadic factor with error strictly less than 2.34e-11 at shift 1e-6. All three cases therefore have Q > 9e-7 I. On H the added terms vanish exactly. Thus the high compression C is strictly positive with common gamma=9e-7. No use of an approximately orthogonal eigenspace as an exact decomposition.

| case | exact augmented margin (decimal) | original full result |
|---|---:|---|
| omit 13,16,17,28,29 | 9.99976628158558e-7 | exact negative Rayleigh -1.9188792950450774e-8 |
| omit 13,16,17,27,28,29 | 9.99976778957278e-7 | exact negative Rayleigh -1.1084049959214439e-7 |
| 31 active | 9.99977001248136e-7 | exact positive lifted primal, old margin 9.32695325472966e-11 |

Both failed matrices have positive low and high blocks, but their full quadratic forms are indefinite. With C > 0, their exact Schur complements A-B C^{-1} B^T must be indefinite or contain a negative direction (indeed each has a negative direction). Thus neither failure can be explained by a high-only negative mode. This establishes a coupling obstruction for the specific two coefficient vectors, not for the whole support family. The 31-active positive control has the same high guarantee. The original fixed bound remains unchanged.

For subsequent selection, approximate Y solving CY=-B^T and define R=CY+B^T, U=A+BY+Y^TB^T+Y^TCY. Then U-R^TR/gamma <= Schur <= U. If x^TUx<0, replay the exact original-coordinate lifted vector; if the lower bound is PSD this proves the full matrix on the physical space. A straddling interval is inconclusive. This specific residual enclosure was derived algebraically; it has not been computed for these archived candidates. Standard Schur reference: Boyd and Vandenberghe, Convex Optimization, Appendix A.5.5; compare Rai et al., arXiv:2411.03680v3 Secs. 2.3, 4.1 and App. D for gap certificates.

Toy control: A=1, C=I_3, B=(3/5,3/5,3/5). Checking only 0,1,2 high coordinates gives Schur 1,16/25,7/25, but jointly -2/25; integer vector (5,-3,-3,-3) has quadratic form -2.

Reproduction: keep the sibling directories `root_verify/` and `high_audit/` as checked in. The published replay also checks the basis, target and low vectors across all three records. Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B replay.py from high_audit; this first replays the original certificates and negative controls, binds all three coefficients and the integer low vectors to the original records, then rebuilds each exact augmented matrix and verifies its dyadic factor. build.py is optional numerical generator, not part of the proof. See the [replay guide](../../../REPLAY.md) for dependencies.
