# Supplementary material for Mathematics

Manuscript: *Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition*.
Document S1 is supplied separately as `mathematics-4594306-supplementary-material.pdf`.
Code S1 contains the mathematical regression checks and reproduction
scripts; Data S1 contains their fixed certificate files, numerical records
and figure data. The supplement includes two numerical studies of classical
stopping rules. The directional
laws have analytic proofs and an exact computer-assisted threshold proof;
the two numerical studies of classical stopping rules do not measure gains
from those laws. A separate replay, `measure_window_certification.py`,
compares the three-step window test of the article's Section 6 with its
classical comparator on the monDEQ trajectories.

Extract Data S1 inside the Code S1 folder, following `README.md`. The paths
below are relative to that assembled folder. The read-only audit uses only
these supplied files. A full replay also needs the two public inputs listed
under "External inputs".

`REVIEW_START_HERE.md` explains how to read the article together with Code S1
and gives the model-free verification commands. Section 4 of the article contains the planar reflection example. Document S1
Section S4.1 carries the five-step trace, with its fixed coordinate file and
exact verification. Section S3.1 demonstrates the new laws on constructed
instances; Section S4.4 derives the additional-observation bound and its exact comparison.

## Proof-only entry

```bash
python run_supplement.py --theory-only
```

This path requires only Python 3.12 and SymPy 1.14.0 (with mpmath 1.3.0).
It reads fixed mathematical certificates, without NumPy, PyTorch, a model,
dataset, network access or numerical search. `THEOREM_VERIFICATION.md`
maps Theorems 1--5 to their parameter ranges, identities, attaining maps,
tail exclusions and verification entries. It distinguishes exact symbolic
and interval checks from finite regression cases and analytic arguments.
The default runner additionally audits the archived application records.

`test_symbolic_certificates.py` verifies the two-step SOS and the two-/three-step
angular Gram identities and minor factorizations for symbolic parameters.
`certify_rotation_counterexample.py` reads
`artifacts/rotation_counterexample_exact.json`, checks all 15 compatibility
inequalities exactly, and proves separation from the entire rotation family
at the fixed fifth-step case. Its derived verification record lists every
slack and the objective interval; the optional discovery branch is never
called by the audit. `test_rotation_certificate.py` checks tamper rejection.
`reflection_counterexample.py` needs no coordinate file: it rebuilds the
planar reflection, iterates it, and proves the rotation bound `b_3 < 3/10` it
beats by the same exact root count. `test_reflection_counterexample.py` moves
each published constant and requires rejection, and also checks the
closed-form constant of Corollary 1 symbolically.
`test_endpoint_revision.py` checks the cached endpoint identity and the
exact 36-versus-29 counterexample to a general step-saving bound.

`test_decision_consequences.py` checks the finite-window and additional-observation
consequences in exact arithmetic, including a common-target comparison with
a restarted bound. It is included in the proof-only entry.

## Code

- `reproduce_mondeq_mnist.py` selects relative-increment thresholds on
  test-disjoint calibration data, audits all 10,000 fp64 test trajectories,
  evaluates one-step tests on released PR candidates, and records setup and
  paired online timings.
- `spectral_enclosure.py` computes the Schur and SVD-residual upper bounds and
  takes their intersection.
- `crosscheck_spectral_high_precision.py` runs the independent 70-digit
  diagnostic.
- `reproduce_value_iteration.py` constructs the exact-rational executable
  certificate.
- `test_value_iteration.py` covers strict thresholds, ties, and tampered
  records.
- `test_certificate_math.py` checks the scalar constructions for orbit closure,
  the uniform threshold quantifier, the constant-decoder convention, the
  one-step rule, and persistent perturbations.
- `test_full_pair_math.py` checks endpoint localization, scalar full-pair
  futures, strict contact, and the original planar obstruction.
- `test_two_step_math.py` checks the two-step algebraic certificates, global
  scalar and planar extremizers, affine comparison, and exact decision flips.
  The analytic proof is in `app_two_step.tex`, with the theorem in
  `body_two_step.tex`; sampled algebra checks do not replace that proof.
- `test_all_future_math.py` checks the third-step Gram identity, fourth-step
  integer matrix and its positive principal minors, exact critical-factor
  bracket, tail cutoffs, and unrestricted same-map secant comparison. The
  all-horizon proof is in `app_all_future.tex`, with the theorem and aligned
  margin test in `body_all_future.tex`. Regression samples are not a substitute
  for the parameter-uniform identities and interval arguments in that proof.
- `test_angular_math.py` checks the angular two-/three-step Gram identities,
  rotation attainment, the rational fourth-step completion at three cutoffs,
  the infinite-tail rational comparison, and certified examples of all three
  maximizing horizons. `body_angular_finite.tex` states the all-angle support
  and trace-classification result, `body_angular.tex` states the all-future
  result, and `app_angular.tex` proves their claims.
- `test_phase_boundary.py` verifies the threshold parameterization, three
  third-step and four fourth-step rational multiplier vectors, their matrix
  positivity and interval coverage, and the aligned quartic elimination.
- `tail_lemmas.py` proves the required polynomial signs on three closed
  rational intervals by exact root counts and rational evaluations, including
  degree-56 polynomials. It also checks the aligned elimination and excludes
  cofactor roots by exact counting. Both this script and the threshold tests
  run automatically in `python run_supplement.py`; the proof is in
  `app_curve.tex`, with the theorem in `body_curve.tex`.
- `test_mondeq_trace_logic.py` checks one-based stopping indices, future-change
  masks, released PR equations, candidate summaries, both spectral routes, and
  the one-prediction-per-iteration trace shape.
- `make_mondeq_figure.py` creates the stopping and $q_t^*$ figures and their
  summaries.
- `measure_window_certification.py` replays the monDEQ trajectories from the
  public checkpoint and compares the exact three-step window test with the
  classical comparator $Ld(\bar q+\bar q^2+\bar q^3)$ at every state and
  competing class. It checks the replay against `mondeq_mnist10k_traces.npz`,
  the closed-form supports against a dense angle scan, and every certified
  window against the recorded continuation. Output:
  `artifacts/mondeq_window_certification.json`.
- `make_theory_figure.py` creates the information-ball geometry figure.
- `make_directional_figure.py` renders the existing planar crossing witness
  and angular support formulas. It checks the witness coordinates and the
  three certified table intervals before saving the figure and plot data;
  the curves are illustrations, not additional mathematical certificates.
- `make_synthetic_sweep.py` creates the analytic contraction-bound sensitivity
  sweep.
- `audit_manuscript.py` checks the archived headline claims, the dense values
  and tables in Document S1, and the two SHA-256 digests recorded in
  this manifest.
- `audit_references.py` compares the static metadata audit with the bibliography
  keys and checks rendered bibliographies for known formatting errors.
- Selected `body_*.tex` files are audit inputs for claim scope. This
  group includes `app_b.tex` and `body_repro.tex`.
- `build_supplement.py` rebuilds a deterministic archive from the supplied
  files and verifies them against `release_manifest.json` before packaging.
  It requires no repository checkout.
- `run_supplement.py` runs either the read-only audit or a full replay from the
  public inputs; `--theory-only` selects the model-free certificate checks.
- `requirements_supplement.txt` records the package versions used for the
  archived run.

## Archived records

- `artifacts/mondeq_mnist10k.json`;
- `artifacts/mondeq_mnist10k_traces.npz`;
- `artifacts/mondeq_alpha_grid.csv`;
- `artifacts/mondeq_settle_10k.csv`;
- `artifacts/mondeq_settle_10k.json`;
- `artifacts/mondeq_qstar_10k.csv`;
- `artifacts/mondeq_qstar_10k.json`;
- `artifacts/mondeq_spectral_high_precision.json`;
- `artifacts/mondeq_window_certification.json`;
- `artifacts/fig_information_ball.svg`;
- `artifacts/fig_information_ball.png`;
- `artifacts/fig_directional_geometry.svg`;
- `artifacts/fig_directional_geometry.png`;
- `artifacts/directional_support_plot.csv`;
- `artifacts/value_iteration_exact.json` (the exact MDP specification in its
  `mdp` field has canonical-JSON SHA-256
  `b3cee7f42e1831b0dca35f8ee899cf8eb051f1fcccdc14b2a43fff3348214bbb`,
  stored in the record as `mdp_sha256` and rechecked by
  `reproduce_value_iteration.py`);
- `artifacts/synthetic_qbar_sweep.csv`;
- `artifacts/synthetic_qbar_sweep.json`;
- `artifacts/reference_metadata_audit.json`.

The archive also includes the directional diagnostics and their scripts:
`phase_boundary.py`, `angular_certificates.py`, `free_family_margin.py`,
`rotation_extremality.py`, `measure_decision_angle.py`,
`measure_full_pair_rule.py`, `measure_all_future_gap.py`, and
`directional_ceiling.py` (with `make_ceiling_figure.py` and
`test_directional_ceiling.py`), with the corresponding JSON records in
`artifacts/`. These distinguish exact identities
and rational witnesses from floating-point searches and timing measurements.
The high-factor rotation searches remain numerical observations. The full-pair
endpoint timing study evaluates a classical endpoint enclosure. The full
replay also reruns `measure_decision_angle.py` and
`measure_window_certification.py`.

`measure_cached_endpoint.py` and `artifacts/mondeq_cached_endpoint.json`
add a three-way comparison of norm-only, explicit-direction full-pair and
cached-logit full-pair checks on that same frozen checkpoint and test set.
The record first checks all-step and first-acceptance equality, then stores
ten cyclically paired uninstrumented totals and separate instrumented
iteration/readout/check/residual costs. `test_cached_endpoint.py` checks
the implementation, including changed winners, affine offsets, ties and
zero increments. This optional implementation test requires PyTorch and is
not called by the proof-only runner. No training or parameter tuning is done.
To repeat that comparison from the supplement root, supply the same inputs:

```bash
python measure_cached_endpoint.py --checkpoint /path/to/mnist_fc_model_trained.pt --data /path/to/data_mnist --output /path/to/new_timing_record.json
```

Runtime values are observations on one implementation and machine, not
certificate guarantees or gains from the new all-future theorems.

The manuscript figure PDFs in `figs/` are regenerated by the figure scripts.
The information-ball script also writes an editable SVG and a 600 dpi PNG
preview to `artifacts/`, keeping non-manuscript renditions out of `figs/`.
The directional-geometry script writes an SVG, a 300 dpi PNG, and a CSV of
the three support curves. The directional geometry and proved-region figures
appear in the main text; stopping curves, the information-ball,
contraction-bound sweep, and margin/increment diagnostics appear in Document S1.
The damping and released-solver equations are in
`app_mondeq_methods.tex`; the spectral-enclosure derivation and counterexample
to a residual--Rayleigh shortcut are in `app_spectral.tex`.

## External inputs

- Public monDEQ repository and checkpoint:
  <https://github.com/locuslab/monotone_op_net>, file
  `mnist_fc_model_trained.pt` at the repository root, commit `6c224c4`
  (2020-06-22, the current `master`). The checkpoint SHA-256 is
  `3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2`.
- The standard torchvision MNIST split, normalized by mean `0.1307` and
  standard deviation `0.3081`. This study uses training indices
  50,000--59,999 only to calibrate empirical baselines and uses the canonical
  10,000-image test split only for reporting. The calibration images are
  disjoint from the test set, but they may have been used to train the released
  checkpoint.

The archived run used Python 3.12.13, PyTorch 2.10.0+cu128 on CPU, 24 PyTorch
threads, and fp64 arithmetic on an Intel i9-14900K. Mixed precision was
disabled, TF32 did not apply to the CPU path, and denormal flushing was
disabled. The artifact also records the PyTorch/MKL and NumPy/OpenBLAS build
configurations.

For outward bounds, the code inflates round-to-nearest fp64 errors by
$\gamma_n$ and then applies `numpy.nextafter` at each outward endpoint. It does
not change the processor rounding mode. The paper certifies the contraction
factor, not every operation performed by the fp64 executable.

The audit enforces the archived headline timings only in the recorded
i9-14900K, 24-thread environment. On other hardware, it still checks the timing
array shapes, paired ratios, and break-even arithmetic, but treats the
wall-clock values as observations rather than requiring them to match the
paper's machine.

Create or activate a Python 3.12 environment and install the pinned runtime
dependencies before the first run:

```bash
python -m pip install -r requirements_supplement.txt
```

From this directory, run the archived read-only audit with:

```bash
python run_supplement.py
```

This command performs the mathematical unit tests, exact polynomial tail
verification, exact value-iteration replay check, manuscript-data audit, and
reference-ledger audit. It requires no checkpoint, dataset download, or network
access. Successful execution verifies the shipped checks; it is not an
independent formal verification of every argument in the manuscript.

If the dependencies are installed in a different interpreter, pass it
explicitly, for example `python run_supplement.py --python /path/to/python`.

Recompute the original value-iteration and monDEQ studies and the manuscript
figures with explicit public-input locations using:

```bash
python run_supplement.py --full \
  --checkpoint /path/to/mnist_fc_model_trained.pt \
  --mnist-root /path/to/torchvision-data
```

Add `--download-mnist` to the full-replay command only when a network download
is needed. The reproduction script verifies the checkpoint digest before it
evaluates the model.

The `--full` option audits but does not regenerate the later directional
searches, decision-angle census, or full-pair endpoint timing record. Their
separate scripts are listed above. In particular, the reported angle census
uses `--images 10000 --iterations 300`; pass the same explicit checkpoint and
MNIST locations via `--checkpoint` and `--data` to the measurement scripts.
Those optional reruns are distinct from the exact proof checks, which always
run in the default audit.
