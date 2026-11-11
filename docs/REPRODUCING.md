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

If the repository is private, download the asset with an authenticated GitHub
CLI session first, then pass that local ZIP to `fetch_data.py --archive`:

```bash
gh release download v1.0.0 --repo ryannL057/contraction-orbit-geometry \
  --pattern mathematics-4594306-data.zip --dir /absolute/path/to/downloads
```

The default `fetch_data.py` download uses the public release URL and needs the
repository to be public. CI uses its read-only repository token to download the
same asset, then performs the same integrity checks.

Use the original flat Data S1 archive from this repository's Release for this
command. A differently packaged publisher ZIP has a different checksum. The
original Code S1 and Data S1 ZIPs can also be assembled manually using their
included instructions, then verified with `python build_supplement.py --verify-only`.

## Recompute the numerical studies

Full recomputation needs the public pretrained monDEQ checkpoint and the MNIST
training and test splits. See the original
[input provenance and command details](../artifact/SUPPLEMENT_MANIFEST.md).
Use the checkpoint identified there; the script checks its SHA-256 digest.
No retraining is part of the paper's protocol.

The original replay scripts write outputs beside their source files. Run them
in a separate copy so the frozen publication snapshot remains available:

```bash
python -m pip install -r requirements-full.txt
python fetch_data.py
python -c "import shutil; shutil.copytree('artifact', 'replay')"
python replay/run_supplement.py --full \
  --checkpoint /absolute/path/mnist_fc_model_trained.pt \
  --mnist-root /absolute/path/mnist
```

The copy command intentionally refuses an existing `replay/` directory. Choose a
new destination for another run. Add `--download-mnist` to the original replay
command if the dataset is absent and you want torchvision to retrieve it.

The preserved `--full` runner recomputes value iteration, the synthetic sweep,
the main monDEQ Picard/PR study, the decision-angle and three-step-window studies,
the spectral cross-check, and the information-ball, directional-geometry and
monDEQ summary figures. It then runs the original audit, which also consumes
other records retained in the copied artifact.

The following records have separate reproduction scripts and are **not rerun by
`--full`**:

| Additional record | Separate entry point |
| --- | --- |
| Cached-logit endpoint timing comparison | [measure_cached_endpoint.py](../artifact/measure_cached_endpoint.py) |
| Explicit full-pair endpoint comparison | [measure_full_pair_rule.py](../artifact/measure_full_pair_rule.py) |
| Directional gap and ceiling searches | [measure_all_future_gap.py](../artifact/measure_all_future_gap.py), [directional_ceiling.py](../artifact/directional_ceiling.py) |

Their settings and record descriptions are in the original supplement manifest.
For example, the cached-endpoint comparison can be rerun in the separate copy:

```bash
python replay/measure_cached_endpoint.py \
  --checkpoint /absolute/path/mnist_fc_model_trained.pt \
  --data /absolute/path/mnist \
  --output replay/artifacts/mondeq_cached_endpoint.json
```

Timings depend on hardware. Operator bounds are enclosed, while monDEQ states and margins use ordinary fp64
arithmetic. The experiment does not claim a fully interval-certified trajectory
or demonstrate a runtime benefit from the directional window test.

## Repository checks

```bash
python -m unittest discover -s tests -v
python examples/backward_bound.py
python reproduce.py
```

The first command tests the new release tools using temporary real files and ZIPs,
including missing/corrupt evidence, selective extraction and
preservation of existing local data. The final command runs the original theory
checks. CI runs these on a fresh Ubuntu checkout with Python 3.12.13. Release CI
also installs the CPU numerical environment and audits the downloaded records.

The verification scripts resolve their artifact relative to their own locations,
so an absolute invocation of `reproduce.py` works from another working directory.
The installation examples above assume you are at the repository root.
