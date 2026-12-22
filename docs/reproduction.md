# Reproduction guide

There are three levels, and you can stop after any of them. Level 3 uses the packages and the trajectories installed in level 2.

| Level | What it checks | Python | Downloads | Writes to | Time |
| --- | --- | --- | --- | --- | --- |
| 1 | The theorems | 3.10 or later | nothing | nothing | 5 seconds |
| 2 | The archived experiment records | 3.11 to 3.13 | trajectories, 64 MB | `supplement/artifacts/` | 20 seconds |
| 3 | The MNIST experiments, run again | 3.11 to 3.13 | network and MNIST, 12 MB | `data/`, `replay/mnist/` | 6 to 10 minutes |

Run every command from the root of the repository, in the environment from the [quick start](../README.md#quick-start). On Windows, `.venv\Scripts\Activate.ps1` activates it in PowerShell. Everything runs on the CPU, and `--help` lists the options of each script.

## 1. Theorems

```bash
python -m pip install -e ".[paper]"
python scripts/verify_supplement.py
```

The first command adds SymPy. The second checks the SHA-256 digest of every published file and then runs the verification programs of the supplement in a temporary copy: 105 regression tests, the rational matrices and multipliers, the symbolic identities, the polynomial signs and both counterexamples. The [results index](results.md) shows which program belongs to which theorem.

## 2. Archived experiment records

```bash
python -m pip install -r supplement/requirements_supplement.txt
python scripts/fetch_data.py
python scripts/verify_supplement.py audit
```

The first command installs the package versions used for the paper, including PyTorch 2.10.0. Keep that version, because newer ones may refuse the file format of the released network (2.16 does). To avoid the much larger CUDA build on Linux, install PyTorch first:

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
```

`fetch_data.py` downloads Data S1 and installs its trajectory file after checking the digest. If you already have `mathematics-4594306-data.zip`, use `python scripts/fetch_data.py --archive path/to/the.zip`. The audit then compares the numbers printed in the paper with the archived records and repeats the exact value-iteration study. It does not run the network.

## 3. MNIST experiments

```bash
python scripts/reproduce_mnist.py
```

This runs the paper's seven MNIST programs again, in new and empty result folders, on the released network. Nothing is trained. Results, logs and a `report.json` go to `replay/mnist/`; to run again, choose another folder with `--output`.

| Program in `supplement/` | What it measures |
| --- | --- |
| `reproduce_mondeq_mnist.py` | Classical stopping rules on 10,000 test images, 300 iterations each, with thresholds chosen on 10,000 separate images |
| `measure_decision_angle.py` | The angle between each observed step and the class boundaries |
| `measure_window_certification.py` | The three-step comparison of Section 6 |
| `measure_full_pair_rule.py` | The stopping rule that uses both ends of the observed step |
| `measure_cached_endpoint.py` | The same rule, computed from stored class scores |
| `crosscheck_spectral_high_precision.py` | The largest singular value behind the contraction bound, with 70 digits |
| `make_mondeq_figure.py` | The two monDEQ figures of the supplementary PDF and their data |

The script then compares the new results with the published ones:

- Stopping indices, predicted classes and all certification counts must be equal.
- Other numbers must agree within a relative error of 10⁻¹⁰ or an absolute error of 10⁻¹², whichever is larger.
- A few statistics run over all pairs of a state and a competing class whose last step is longer than 10⁻¹³, 14 million in total. Steps of that size are rounding error, so the processor and the number of threads decide which pairs are counted. Here the counts may differ by 1000 pairs, and the averages, medians, minima and certified shares by 0.001.
- Three diagnostics measure rounding error itself and only have to stay below fixed limits. The digests of computed matrices are not compared, because the last bits of a matrix depend on the machine.
- Wall-clock times only have to be consistent: medians, quartiles and speedups must follow from the recorded rounds.

### Our reruns

On 22 December 2026 (UTC) we repeated all seven programs from a fresh clone, with the network and MNIST downloaded again and 24 threads on an Intel Core i9-14900K. Every comparison passed. The run took 6 minutes, and every array in the new trajectory file was identical to the published one. The [full record](mnist-reproduction.json) is in this repository.

| Quantity | Published | Rerun |
| --- | ---: | ---: |
| Test accuracy after 300 iterations | 98.19% | 98.19% |
| Mean stopping index, damped iteration | 15.2159 | 15.2159 |
| Mean stopping index, Peaceman-Rachford iteration | 5.1014 | 5.1014 |
| Mean stopping index, rule with both ends of the step | 11.8407 | 11.8407 |
| Seconds for 300 iterations on all test images | 0.246 | 0.218 |
| Seconds until the damped iteration stops | 0.097 | 0.070 |

The seconds change from run to run. In an earlier rerun on the same processor model they were 0.334 and 0.171.

Eight further runs used 1 to 16 threads, two of them without the newer vector instructions, to change the rounding. Every stopping index, predicted class and certification count stayed equal to the published one, and the statistics over pairs moved by at most 306 pairs and 0.0004. The limits above were set after the first six of these runs. The last two, with 6 and 16 threads, passed them.

## Known differences

- In the published `mondeq_full_pair_endpoint.json`, the field `aligned_radius_ratio` holds 0.5255. That is the value for an orthogonal step, 1/(1 + *q*); the aligned value, (1 − *q*)/(1 + *q*), is 0.0510. The program computes both correctly, no other result uses the field, and the rerun checks both values against their formulas.
- The supplement has its own rerun command, `run_supplement.py --full`. On the processor used for the paper it also compares the new wall-clock times with the printed ones, and it can fail for that reason alone. `reproduce_mnist.py` avoids this.

## Other programs

The value-iteration study, the synthetic sweep and the numerical searches do not involve MNIST. The [supplement's manifest](../supplement/SUPPLEMENT_MANIFEST.md) describes them. Programs that write files should run in a copy of `supplement/`, because the checks above reject a modified one.

## Automatic checks

Every push to `main` and every pull request runs the package's tests and examples on Python 3.10, 3.12 and 3.14, the checks of level 1, the network example with its comparison to the published record, and the [tour](../examples/tour.ipynb). Level 2 can be started by hand from the Actions tab. Level 3 is not part of the automatic checks.
