# Reproducing the paper

The default entry is the exact mathematical verifier. Other levels add archived
numerical records or recompute the application studies from external inputs.
Use Python 3.12; the original execution environment was Python 3.12.13.

The README uses a Unix shell for environment setup. On Windows, create the
environment with `py -3.12 -m venv .venv` and activate it with
`.venv\Scripts\Activate.ps1` in PowerShell.

## Mathematical checks

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

This installs SymPy 1.14.0 and mpmath 1.3.0. The entry verifies artifact hashes,
then delegates to the unchanged `artifact/run_supplement.py --theory-only`.
It checks 105 regressions, fixed rational matrices and multipliers, symbolic
identities, exact polynomial signs and the two supplied non-rotation witnesses.

The [theorem map](../artifact/THEOREM_VERIFICATION.md) records each theorem's
parameter range, certificate, attaining construction and remaining analytic
argument. Passing the executable checks is not a formal proof of every analytic
argument or an extension to unproved parameter ranges.

## Archived application audit

For a public repository, the optional data can be downloaded directly:

```bash
python -m pip install -r requirements-full.txt
python fetch_data.py
python reproduce.py audit
```

The full pinned requirements are preserved in
[`artifact/requirements_supplement.txt`](../artifact/requirements_supplement.txt).
They include NumPy, PyTorch, torchvision, SciPy and Matplotlib. GPU hardware is
not needed for this audit; a CPU PyTorch installation can be used.

`fetch_data.py` downloads the original Data S1 release asset and checks its exact
size and SHA-256 digest before extracting the named trajectory. It checks the
trajectory again before installing it. Existing valid data is reused; a different
local file is preserved and reported as an error. Move that file aside deliberately
if you want to install the original trajectory in its place.

After the optional download and dependency installation, this audit runs offline.
It verifies the archived numerical records, exact-rational value-iteration result,
manuscript anchors and reference metadata. It does not rerun the model on MNIST.

To use an already downloaded release asset:

```bash
python fetch_data.py --archive /absolute/path/mathematics-4594306-data.zip
python reproduce.py verify --require-data
```

### Private repository download

If the repository is private, replace `python fetch_data.py` above with an
authenticated download. Use an authenticated GitHub
CLI session first, then pass that local ZIP to `fetch_data.py --archive`:

```bash
gh release download v1.0.0 --repo ryannL057/contraction-orbit-geometry \
  --pattern mathematics-4594306-data.zip --dir /absolute/path/to/downloads
python fetch_data.py --archive /absolute/path/to/downloads/mathematics-4594306-data.zip
```

The default `fetch_data.py` download uses the public release URL and needs the
repository to be public. CI uses its read-only repository token to download the
same asset, then performs the same integrity checks.

Use the original flat Data S1 archive from this repository's Release for this
command. A differently packaged publisher ZIP has a different checksum. The
original Code S1 and Data S1 ZIPs can also be assembled manually using their
included instructions, then verified with `python build_supplement.py --verify-only`.

## Recompute all MNIST studies

The [completed reproduction check](MNIST_REPRODUCTION.md) records the tested
environment, results and a known label discrepancy in the original archive.

Full recomputation needs the public pretrained monDEQ checkpoint and the MNIST
training and test splits. See the original
[input provenance and command details](../artifact/SUPPLEMENT_MANIFEST.md).
Use the checkpoint identified there; the script checks its SHA-256 digest.
No retraining is part of the paper's protocol.

After installing the numerical dependencies and the archived trajectory above,
run the new entry point with the two external inputs:

```bash
python reproduce_mnist.py \
  --checkpoint /absolute/path/mnist_fc_model_trained.pt \
  --mnist-root /absolute/path/mnist
```

The command creates `replay/mnist/` and refuses to overwrite an existing directory.
Use `--output /path/to/a/new/run` for another run. It copies the original Python
programs into `work/`, starts with empty result directories, and runs:

1. The full Picard/PR study: all 10,000 test images and 10,000 training images
   reserved for calibration, 300 Picard steps, and the original timing protocol.
2. The decision-angle census on all 10,000 images and 300 steps.
3. The finite-window comparison, checked against the published trajectory.
4. The explicit full-pair endpoint experiment and timings.
5. The cached-logit endpoint experiment, including separate component timings.
6. The independent 70-digit spectral cross-check.
7. The two monDEQ figures and their CSV/JSON summaries.

Every timed experiment uses two warmup rounds and ten measured rounds. The
default is 24 CPU threads, as in the paper; use `--threads N` for another machine.
The runner sets NumPy/OpenBLAS to one thread. Add `--download-mnist` if the dataset
is absent and you want torchvision to retrieve it.

Per-program output goes to `logs/`. `report.json` records each completed step,
the numerical comparisons, and the new timings. A failed or interrupted run
does not receive a successful report. The original `artifact/` is verified
before and after execution.

### What counts as a successful reproduction

The checker compares eight JSON records, three CSV files and all trajectory
arrays with the frozen publication. Integer and Boolean trajectory entries must
match exactly; floating-point comparisons use `rtol=1e-10`, `atol=1e-12`.
The fixed operator and its 70-digit singular value retain exact identity checks.
Window replay errors are bounded, so a smaller error is accepted: absolute
increment error must be at most `1e-12`, and the closed-form/grid diagnostic must
remain at most `3.4e-10`.
It checks the timing sample counts, finite positive durations, medians,
quantiles, paired ratios, component totals and setup break-even arithmetic.

New wall-clock times and speedup ratios are measurements on the current machine.
They do not have to equal the paper's old measurements or preserve their ranking.
Operator bounds are enclosed, while monDEQ states and margins use ordinary fp64
arithmetic. The experiment does not claim a fully interval-certified trajectory
or a runtime benefit from the directional window test.

### Other supplementary programs

The original `artifact/run_supplement.py --full` is preserved as published. It
reruns several studies, retains the two endpoint records, and ends with an audit
that checks old manuscript timings. Consequently, new timings can make that
command fail even when the numerical results agree. Use `reproduce_mnist.py`
for a complete fresh MNIST run and `reproduce.py audit` for the frozen archive.

The exact value-iteration study, synthetic contraction sweep and directional
gap/ceiling searches are separate from MNIST. Their original programs and inputs
remain in [the supplement manifest](../artifact/SUPPLEMENT_MANIFEST.md). Run any
program that writes outputs in a separate copy of `artifact/`.

## Repository checks

```bash
python -m unittest discover -s tests -v
python examples/backward_bound.py
python reproduce.py
```

The first command tests download integrity, preservation of existing files,
isolated replay setup and numerical/timing validation. The numerical tests need
NumPy; they are skipped in the minimal theory environment. The final command runs
the original theory checks. CI tests both environments on fresh Ubuntu checkouts
with Python 3.12.13. Release CI also audits the downloaded numerical records.
CI does not run the full checkpoint/MNIST experiment.

## Known archive label discrepancy

The published `mondeq_full_pair_endpoint.json` stores `0.5255078462373287`
under `aligned_radius_ratio` and has no `orthogonal_radius_ratio` field.
That number is the orthogonal value `1/(1+q)`. The aligned value is
`(1-q)/(1+q)`, approximately `0.05101569247465747` at the recorded contraction
bound. The original `measure_full_pair_rule.py` already computes both formulas
correctly, so a fresh run has one additional field and a different aligned value.

The frozen JSON is preserved. The new checker explicitly validates both fresh
fields against their formulas and lists this discrepancy in `report.json`.
All other numerical fields remain subject to the usual comparison. The label
does not enter the stopping-rule computation, and the mean stopping indices
`15.2159` and `11.8407` are unaffected.

The verification scripts resolve their artifact relative to their own locations,
so an absolute invocation of `reproduce.py` works from another working directory.
The installation examples above assume you are at the repository root.
