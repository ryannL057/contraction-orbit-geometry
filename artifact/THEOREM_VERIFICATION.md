# Theorem-to-verification map

For *Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition*.
First extract Data S1 inside Code S1 as described in `README.md`.
Run from the assembled Code S1 root:

```bash
python run_supplement.py --theory-only
```

This path needs only Python 3.12 and SymPy 1.14.0 (with mpmath 1.3.0).
It does not load NumPy, PyTorch, MNIST or a checkpoint; it never searches
for multipliers or calls a numerical optimizer. It reads fixed certificates
and executes symbolic, rational and exact root-count checks. The default
`python run_supplement.py` additionally audits the application records.

The labels below are stable LaTeX identifiers; theorem numbers refer to the
article. The program is a reproducible check of the stated
certificate calculations, not a formal verification of every analytic proof.

| Result and parameter range | Upper-bound certificate / identity | Attainment | Later-time exclusion | Verification entry and analytic remainder |
| --- | --- | --- | --- | --- |
| Theorem 1 (`thm:two-step-backward`), second step, `0<q<1`, aligned direction; scalar and affine comparisons | Two SOS identities in main Section 3 (`app_two_step.tex`), split at `q=1/2` | Global scalar V-map; planar scaled rotation; scalar affine map for the small-factor affine case | Not an all-future claim | `test_symbolic_certificates.py` checks both identities in free Gram entries for symbolic q; `test_two_step_math.py` checks exact attaining examples. The dimension reduction, affine upper bound and universal map arguments remain analytic. |
| Theorem 2 (`thm:angular-finite`), all c in `[-1,1]`; j=2 for `1/2<=q<1`, j=3 for `4/5<=q<1` | Appendix A identities `eq:angular-two-identity` and `eq:angular-three-identity`, their explicit multiplier vectors and quadratic remainders | Globally defined planar rotations; trace rigidity for `-1<c<1` | Finite horizons only | `test_symbolic_certificates.py` checks the full parameter-symbolic Gram identities and principal-minor factorizations; `test_angular_math.py` checks exact rotation examples. Parameterization coverage, sign arguments, equality classification and extension remain the analytic proof in `app_angular.tex`. |
| Theorem 3 (`thm:all-future-backward`), c=1; bound qd iff `q<=q_dagger` | Third-step specialization of Theorem 2; fixed fourth-step integer matrix and rational multipliers in Appendix B | First-step reflection below threshold; third-step planar witness above it | Endpoint-region tail estimate and cutoff comparisons in Appendix B | `test_all_future_math.py` verifies the integer matrix, all leading minors, critical-factor bracket and rational tail cutoffs. `tail_lemmas.py` also checks the aligned elimination exactly. The monotonicity and interval reduction arguments are in `app_all_future.tex`. |
| Theorem 4 (`thm:threshold-curve`), necessity for all `0<q<1`, `-1<=c<=1`; sufficiency for `1/2<=q<=1067/1250`, `22/27<=c<=1` | Three third-step and four fourth-step fixed rational multiplier vectors in Appendix C | A maximizing angle in the defining rotation objective gives each necessary witness; no restricted angular parameterization is needed | Three closed factor intervals, with tails beginning at k=3, 4 and 5 | `test_phase_boundary.py` checks all seven vectors, positive definiteness and bounds, that the rungs of each ladder chain, and that the three tail segments tile `[1/2,1067/1250]` and leave no horizon of any segment uncovered by an exact support or a ladder. `tail_lemmas.py` verifies every polynomial sign on the three closed intervals by exact root counts and one sign evaluation at the rational midpoint, up to degree 56. The angular nesting and reduction to these intervals remain analytic in `app_curve.tex`. |
| Theorem 5 (`thm:angular-future`), `4/5<=q<=83/100`, `199/200<=c<=1` | Theorem 2 for k=2,3; fixed fourth-step completion with three rational cutoffs in Appendix A | First-step map or the second-/third-step rotation, whichever support is largest | Exact fourth-step cutoffs; endpoint-region Young bound for all k>=5 | `test_angular_math.py` checks all cutoffs, the strict tail comparison and the three exact dominance intervals. Monotonicity extending the corner calculations to the rectangle is explained in `app_angular.tex`. |

## Derived decision consequences

Section 6's finite-window condition `eq:finite-window-margin` combines the
attained supports of Theorem 2. Its comparison is with the classical bound
over the same number of future steps. The observation correction
`eq:observed-prefix-bound` retains the first summand of Corollary 1;
Document S1, Section `supp:observed-prefix`, derives the recentered comparator
and the exact example `eq:prefix-comparison-example`.

`test_decision_consequences.py` checks the cached-margin identity with a fixed
class pair, finite-window expiry, the correction and its globally compatible
observations, the common target/centre/units of the restarted comparison, and
the effect of uncertainty in the reference trace. These exact checks are
included in `--theory-only`. The universal implications follow from the
theorem and corollary; readout scheduling and computational savings are
proposed uses without empirical validation here.

## The two counterexamples and additional fixed evidence

- Information-radius and classical endpoint/scalar claims:
  `test_certificate_math.py` and `test_full_pair_math.py`, with analytic
  proofs in Document S1 (`supp_baseline_proofs.tex` and `body_full_pair.tex`).
- Example `ex:reflection-nonrotation`, in Section 4's subsection
  `sec:rotation-failure`: a planar reflection at `q=2/5`, `c=9/10`.
  `F(z)=qR(z+xi)` with `R` the reflection sending `xi` to `-a`, where
  `a=(9/10,sqrt(19)/10)`. `R` is orthogonal, so the Lipschitz constant is `q`
  exactly and the map is globally defined; no interpolation step is involved.
  Iterating gives `-<a,F^3(0)> = 8/25`, and `reflection_counterexample.py`
  proves `b_3(2/5,9/10) < 3/10` by the same `t=tan(theta/2)` substitution and
  exact root count, with `theta=pi` checked separately. The separation is
  greater than `1/50`. Because `2/5 < 4/5`, this also shows the third-step factor
  hypothesis of Theorem 2 cannot simply be dropped; it does not locate the
  exact threshold. `test_reflection_counterexample.py` moves each published
  constant in turn and requires the verifier to reject it.
  This separates the witness from scaled rotations, not from all affine
  contractions, and claims neither minimum dimension nor minimum horizon.
- Example `ex:five-step-nonrotation`, in Document S1 (`supp_directional_extensions.tex`): a five-step
  non-rotation witness at `q=11/20`, `c=7/10` with a larger separation.
  `artifacts/rotation_counterexample_exact.json` fixes all five future points
  in seven coordinates, relative to `u=-e_1`, `v=0`. The direction is
  `(7/10,sqrt(51)/10,0,...,0)`.
  `certify_rotation_counterexample.py` checks all 15 squared Lipschitz
  slacks as strictly positive fractions, encloses the objective, and proves
  a uniform rotation upper bound using `t=tan(theta/2)` and exact root counts
  on `[0,+infinity)`, with the endpoint theta=pi checked separately.
  The displacement is `>51279/100000`, the rotation support is
  `<243911/500000`, and the gap is `>3121/125000`.
  `artifacts/rotation_counterexample_verification.json` lists every exact
  slack and the objective interval. `test_rotation_certificate.py` also
  checks rejection of tampered coordinates and a false rotation bound.
  This separates the witness from scaled rotations, not from all affine
  contractions, and makes no claim that seven dimensions are necessary.
- Cached endpoint identity and the exact 36-versus-29 stopping counterexample:
  `test_endpoint_revision.py`. These concern a classical endpoint test,
  not a new all-future theorem.

## Discovery is not verification

`angular_certificates.py`, `free_family_margin.py`, `rotation_extremality.py`
and the numerical routines in `phase_boundary.py` are discovery/diagnostic
tools. They are not called by the proof-only verifier. The optional
`--discover` branch of `certify_rotation_counterexample.py` is likewise
excluded; it refuses to overwrite an existing certificate.

The historical five-step summary did not contain coordinates. The supplied
rational witness was rediscovered for that same fixed case, then checked
exactly; it is not presented as the original floating-point optimizer output.
The seven-coordinate rational trace carries no claim of exact rank five.
High-factor searches remain numerical observations only. No all-horizon,
all-angle or factor-interval result is inferred from their tested points.

## Printed certificate details

Table 3 distinguishes analytic arguments (A), printed finite rational comparisons
(R), and computer-assisted exact root counts (C). Printing the Example 1
polynomial does not remove its computer-assisted root-count step. Theorem 4's
sufficiency uses both printed rational certificates and computer-assisted
closed-interval polynomial signs.

`verify_revision_details.py`, also included in the theory-only command, checks the seven printed minor
bounds and exact angular coefficients against the fixed certificate weights,
the two printed bracket values, the Example 1 polynomial and its root count,
and both motivation examples, including the exact comparison with the
fixed-point-plus-contraction enclosure at $q=17/20$. Exact certificate records are in
`artifacts/revision_certificate_details.json`. The theory-only verifier
continues to check 105 regression tests and its existing exact calculations.
