# 2026-12-25 — AKLT eight-site active-mode obstruction: exact affine families vs a misleading three-mode score

This is Dot's independent AKLT research, not the user's group work. No repository mutation was made. It follows the December 23 retrospective and December 24 structural diagnostic rather than optimizing a boundary-decay constant.

## Question and controls

The meaningful question is which coefficient directions are required or excluded when the eight-site local PSD certificate is near its known positive value. A selected dual mode improving is not sufficient: yesterday's example D([0])-3D([1]) improved three prominent vectors of the 14-site marginal, while its entire trace under that marginal was identically zero. Today we ask whether that affine line, the two-dimensional plane generating it, or that plane plus a single additional direction can reach the historical target δ*=0.350036. Success means an exact positive certificate or an exact exclusion of a stated affine family, not solver infeasibility, coefficient-box restriction, or choosing another tiny decimal.

We restored the December 24 archived replay ZIP and checked every listed SHA-256 hash. The December 17/18 private strict 0.350036 coefficient vector and Gram factor were not found in the attached cloud workspace or matching Library artifacts, so they cannot be called independently replayed today. The public December 8 certificate at δ0=0.3500357 **was** rebuilt and rechecked with the archived integer/dyadic residual verifier: residual row norm 8.264649047052295e−11, strict lifted margin 2.3735350952947706e−10, dimension 1107, 35 directions, exact matching Z7 hash. This is the actual reference coefficient vector used below and is not a new lower bound.

On the 14-site ring, the reduced orbit generator independently regenerated H1 = 210074218513656, H2 = 441311862167932, O = 120559768, S = 99999989206224, matching the previous exact integer totals. The architecture-wide cap is (H2−O)/(6 H1) = 0.35012367274336764… It therefore excludes 0.350124 regardless of coefficient dictionary. This is a control, not an estimate from the physical thermodynamic spectrum.

## Definition of the affine families and exact exclusion

Use the repo's unit spin-2 projector h_j=P^(2)_(j,j+1), P=(h_0+h_6)/2, its reflection-even endpoint-weighted eight-site q(δ) and the 35 public coefficients. Write Q0=q(δ0) for the independently verified public matrix. Write D_w for the coboundary of the reflected Hermitian word w; D_Z is the calibrated Z7 direction, not a newly constructed bond word. A candidate at another δ with changes only in coordinate set J is

    Q0 − (δ−δ0) P + sum_{j in J} x_j D_j, x_j real.

All other coefficients are fixed exactly at the public December 8 values. For test vectors v_i (implemented as integer vectors divided by their Euclidean norm), define a_i = <v_i,Q0 v_i>, p_i = <v_i,P v_i>, d_ij = <v_i,D_j v_i>. These expectations are rational. If nonnegative rational weights y_i sum to one, annihilate every chosen direction exactly, and sum y_i p_i>0, positivity demands

    δ <= δ0 + (sum_i y_i a_i)/(sum_i y_i p_i).

No bound on x_j is needed. The weights are finite-cut dual witnesses, not globally translation-invariant witnesses. For any selected family this is an exact obstruction so long as the right hand side is below the target. An approximate LP only proposes support vectors; rational cross products or a rational matrix inverse then give exact weights and the replay checks every equality and sign.

## Result A: the promising line fails on actual primal low modes

Diagonalize the public primal in all total-spin/reflection sectors of the complete M=0 space. The first four lifted positive eigenvalues are approximately 5.14e−10 (spin 1,−), 6.58e−9 (spin 2,+), 1.65e−8 (spin 1,+), 4.30e−8 (spin 0,+); the next is 6.33e−6 (spin 1,−). Numerical spectral values are proposals only. On the first two vectors the direction D([0])-3D([1]) moves **opposite** to the sign on yesterday's three selected marginal vectors.

Two integer-rounded primal eigenvector proposals give exact rational inequalities. At δ* the spin 1,+ proposal forces t≥−2.933208147396566e−7; the spin 1,− proposal forces t≤−4.987388042671913e−6 for the affine line with coefficient t. Exact endpoints are stored in direction_holdout.json; their inequality is strict. Thus neither sign of t, nor any magnitude, reaches the target.

## Result B: the entire two-coordinate plane fails

The 132 normalized lowest-mode tests (up to nine per spin/reflection block after removing the exact ground subspace) give a three-vector dual. Approximate support weights are 0.77157280646, 0.13521009235 and 0.09321710119 in spin/reflection blocks (1,−), (2,+), (1,+). The exact rationals are in two_plane.json. Both D([0]) and D([1]) annihilate the weighted mixture exactly. The cap on **arbitrary** independent coefficients is

    δ <= 97281121212230203086795612195250119966917095830582549724071201253/
         277917674238376356930138531129758726179237500000000000000000000000
      ≈ 0.35003574881959454.

The exact trace at 0.350036 is strictly negative (approximately −1.45408e−8).

## Result C: all 33 possible single-coordinate expansions of that plane fail

For each of the 32 remaining published word coordinates and the free Z7 coordinate, independently ask whether allowing precisely that coordinate together with D([0]),D([1]) could reach 0.350036. The first necessary screen excludes 27/32 words using just five distinct integer-rounded proposals, with four positive rational weights per excluded plane. The other five are useful held-out controls: words [0,1,2], [0,1,0], [0,2,5], [0,3,4,3], [0,1,2,0] passed the first finite pool but all failed full-block spectral tests. After one to four adaptive cut additions, each has its own four-vector exact rational exclusion. Allowing the Z7 coefficient itself to vary as the third direction also fails immediately, with exact cap approximately 0.3500357576732632. The initial 27 and final five table plus Z7 cover the 33 third coordinates exactly once. All caps lie between approximately 0.3500357500874 and 0.3500359984952, strictly below target in their exact rational representations, including the latter near-target case. The weakest excluded family is the one adding [0,3]. See word_screen.json, remaining_screen.json, anchor_plane.json.

A direct new independent verifier reconstructs the local 6h Clebsch blocks from their product-basis transitions, not from the polynomial construction in the generator, and evaluates Z7 via two exact seven-site marginal contractions. It evaluates every local word as direct repeated projector action before taking the expectation. All 35 tests passed (the affine line, the two-coordinate plane, and all 33 three-coordinate expansions); every reported rational cap and negative trace matched. Numerical search was used only to choose candidate vectors.

The conclusion is deliberately restricted: the promising plane cannot be repaired by freeing just one of the other existing coordinates while keeping the remainder fixed at this public reference. It does **not** prove that every possible three-coordinate change fails; only changes whose support is contained in {D([0]), D([1]), D_j}. It does not prove that any named word is indispensable or that the full 35-word dictionary is saturated. It does show why a greedy enlargement based on a few selected modes is hazardous even when the extra candidate directions passed the current necessary LP cuts. The right scientific next comparison is unrestricted-coefficient direction subspace selection with a full low-mode oracle and exact dual checks, not a repetition of the same single-word screen.

## Failed numerical searches and anchor ablation

Two attempts were retained as a control rather than relabeling them as mathematical exclusions. The symmetric 18-iteration bounded cutting-plane experiment started both runs from the same public word coefficients, comparing free Z7 with forced-zero Z7. Rounding a near-ground proposal without projecting it correctly contaminated the cut-objective ranking; both runs remained numerically negative, and the unrestricted finite-cut dual gave a spurious near-zero-looking plateau. We corrected this by projecting out the exact ground space and normalizing. The corrected 40-iteration unanchored run with broad coefficient box continued to fail to deliver PSD and gave a **positive**, not negative, finite-cut unrestricted dual. These runs establish no unanchored obstruction. An additional matched-temperature log-sum-exp search, six stages of 100 optimizer iterations, had final true minima approximately −2.10e−5 without anchor and −1.49e−5 with free anchor (both at 0.3500357). The anchored version actually started from the already-certified public point and the entropy objective moved away from it; this is a negative control on the **search surrogate**, not evidence against anchored feasibility. An unconstrained anchor-free exact exclusion remains unresolved. These numerical controls are retained in fit.log, fit2.log, smooth.log and smooth_anchored.log.

## Primary literature comparison

Rai et al., *A Hierarchy of Spectral Gap Certificates for Frustration-Free Spin Systems*, [arXiv:2411.03680v3](https://arxiv.org/html/2411.03680v3), Sec. 2.3 and Appendix A describe the exact local translation-invariance dual and the coboundary freedom; Sec. 4.1 compares finite window AKLT bounds; Appendix D distinguishes certifiable PSD from raw numerical solutions. The Farkas/SDP separation principle is standard. The present construction uses a much narrower affine family of the published AKLT certificate and exact three-/four-vector witnesses to diagnose a specific greedy dictionary-expansion mechanism. It does not establish a higher physical gap, or new general SDP hierarchy, or priority. The repo's endpoint-average/telescope convention is the same as its dated public LOCAL_TO_GLOBAL proof. The full window cap and positive baseline are existing controls, not repeated claims of novelty.

## Replay

From this directory (Python + NumPy, SciPy, SymPy), use

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python replay_exact.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python prior/reference/scripts/verify_primal_exact_binary64.py
    node prior/ring14_generator.mjs

Exact artifacts: direction_holdout.json, two_plane.json, word_screen.json, remaining_screen.json, anchor_plane.json. Generator scripts retain the fixed coefficient basis and every candidate cut step, while replay_exact.py is independent. The archive checksum manifest specifies reference data. To regenerate proposals use anchor_compare.py, direction_holdout.py, two_plane.py, word_screen.py, remaining_screen.py, anchor_plane.py. Replaying exact rational certificates does not depend on reproducing a numerical solver's last eigenvector digits.

## Historical positive-target reconstruction attempt (separate numerical regression)

As the archived private .350036 factor was not available, we tried a fresh local reconstruction from the public coefficient vector, rather than claiming archival restoration. The complete 35-coordinate family was allowed. A linear-program cutting-plane surrogate minimized the infinity norm of the coefficient displacement from the public vector, enforcing 1e−9 slack on every selected normalized test. At each iteration all spin/reflection blocks supplied fresh held-out eigenvectors (up to seven per block). After the predeclared 35 iterations, the largest coefficient displacement was approximately 0.0016663 and the actual smallest lifted eigenvalue remained −1.13764e−9. This improves the numerical proposal over early iterations but is **not PSD** and not an exact re-derivation of .350036. No Gram factor was accepted; the candidate and logs remain in restore_target_fit.json and restore_target.log. The historical December 17/18 proof is neither overturned nor replayed here. Stop instead of chasing remaining floating residuals; the new affine-family proofs above are complete.
