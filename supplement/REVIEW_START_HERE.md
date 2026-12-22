# Reading and checking this manuscript

Manuscript: *Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition*.

Please read the article together with Document S1 and Code S1. The article
states the attaining constructions and the planar reflection explicitly.
Code S1 supplies the fixed rational coordinates of the additional five-step
counterexample and the executable exact polynomial checks.

## Files to keep together

- The article. Section 3 gives class and dimension
  separations and the complete proof of Theorem 1. Section 4 gives directional
  supports, trace rigidity and the planar reflection. Section 5 controls the
  entire future and records the proved ranges in Table 2 and Figure 2.
  Appendices A--C contain the remaining core proofs and long certificates.
  Section 6 derives finite-window decision conditions and a correction after
  another observation. The comparison with restarting at the new state and
  its exact example are in Document S1, Section S4.4.
- Extract Data S1 inside the Code S1 folder as described in `README.md`.
  Run the verification commands below from the assembled Code S1 folder.
- `mathematics-4594306-supplementary-material.pdf`: Document S1, with the classical geometry and decision
  rules, all numerical studies, the fifth-step counterexample, directional
  diagnostics, auxiliary proofs and implementation details.
- The `.tex`, `.bib` and `.aux` files in Code S1 are source and audit inputs.
  The complete manuscript source and PDF build dependencies were supplied
  in the manuscript submission package.

The mathematical checks read the fixed certificates supplied in Data S1.
They need neither the article PDF nor a model or MNIST images.

## Mathematical verification

From the extracted Code S1 root, with Python 3.12 and SymPy 1.14.0
(and its dependency mpmath 1.3.0) installed, run:

```bash
python run_supplement.py --theory-only
```

This checks the fixed mathematical evidence: parameter-symbolic SOS and
Gram identities, rational multiplier certificates, interval signs by exact
polynomial root counts, and both counterexamples. It does not import
NumPy or PyTorch, load empirical data, train a model, or repeat numerical searches.
`THEOREM_VERIFICATION.md` identifies the parameter range and verification
entry for each theorem, and distinguishes those checks from the analytic
arguments that remain to be read.

For the two counterexamples alone:

```bash
python reflection_counterexample.py
python certify_rotation_counterexample.py
```

The fixed coordinates and complete rational-slack report are
`artifacts/rotation_counterexample_exact.json` and
`artifacts/rotation_counterexample_verification.json`.
The example exceeds the scaled-rotation support, not a proved optimum over
all affine maps; its seven-coordinate representation is not a minimum
dimension result. Do not pass `--discover` for verification.

For the additional application-record audit, install the dependencies in
`requirements_supplement.txt` and run `python run_supplement.py`.
This default audit is also offline; new network executions are optional
and are documented separately in `SUPPLEMENT_MANIFEST.md`.

## What passing the checks establishes

Passing verifies the shipped identities, fixed certificates and exact
comparisons. It does not replace reading the proofs of parameterization
coverage, monotonicity, equality classification or global extension.
The authors' execution record provides neither independent referee approval
nor a complete formal verification of the paper. Numerical timings describe
the classical endpoint baselines; they establish no application-scale
benefit from the new all-future laws.

## Printed certificate details

The theory-only command also runs
`verify_revision_details.py`, which checks the certificate data printed in
Tables A2 and A3, the critical-factor bracket, the Example 1 polynomial and
the motivation examples, including the classical endpoint/contraction
comparison at $q=17/20$.

## Three-step window evaluation

`measure_window_certification.py` replays the released monDEQ trajectories and
compares the exact three-step window test (13) of Section 6 with the classical
window comparator. Its record is `artifacts/mondeq_window_certification.json`.
The default read-only audit, `python run_supplement.py`, checks the numbers
printed in Section 6 and Document S1 against this record. A replay needs the
public checkpoint and MNIST test set listed in `SUPPLEMENT_MANIFEST.md`. It
compares certification rates and measures no runtime.
