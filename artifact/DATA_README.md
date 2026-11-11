# Data S1

Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition

Manuscript: mathematics-4594306

This archive contains the 41 data and figure files from the submitted supplement.
All 41 files retain their original names and contents.

## Contents

- `artifacts/rotation_counterexample_exact.json` and the accompanying
  verification reports: fixed rational counterexample coordinates and exact checks.
- Other certificate JSON files and `proved_regions.csv`: recorded mathematical
  certificates, threshold calculations and directional examples.
- `artifacts/value_iteration_exact.json`: the complete exact Markov decision
  process record and its verification data.
- `artifacts/mondeq_mnist10k_traces.npz`: the full archived monDEQ test trajectories.
  The other `mondeq_*` records contain summaries, calibration grids, timing data,
  spectral bounds and directional evaluations.
- The remaining CSV, JSON, PNG and SVG files in `artifacts/`, and the PDFs in
  `figs/`: numerical tables, synthetic examples, figure data and rendered figures.
- `artifacts/reference_metadata_audit.json`: the archived reference metadata ledger.

The trained checkpoint and original MNIST images are external inputs. Their
sources and identification details are documented in Code S1's
`SUPPLEMENT_MANIFEST.md`.

## Use with Code S1

Extract `mathematics-4594306-code.zip` first. Then extract this archive inside the resulting
`mathematics-4594306-code` folder:

```bash
unzip mathematics-4594306-data.zip -d mathematics-4594306-code
```

This puts `artifacts/` and `figs/` beside `run_supplement.py`.
Follow Code S1's `README.md` to verify the files and run the checks.
`DATA_SHA256.json` lists the SHA-256 digest of each of the 41 original files.
