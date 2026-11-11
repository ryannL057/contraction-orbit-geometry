# MNIST reproduction check

The complete checkpoint/MNIST replay finished successfully on
2026-11-11 (UTC), using freshly downloaded public inputs and a new
empty results directory. All seven original programs ran; the final command
exited with status 0. The run took 9.4 minutes.

The [machine-readable record](mnist-reproduction.json) contains the input checks,
execution environment, program results, comparison details and timing summaries.
Follow [the reproduction guide](REPRODUCING.md#recompute-all-mnist-studies) to
repeat the run.

## Inputs and execution

We downloaded the [public monDEQ checkpoint](https://raw.githubusercontent.com/locuslab/monotone_op_net/6c224c4/mnist_fc_model_trained.pt)
and fetched MNIST through torchvision. The checkpoint matched the paper's digest;
all four MNIST resources matched torchvision's official checksums and the input
files used in the original workspace.

The replay used all 10,000 test images and training indices 50,000–59,999 for
calibration, with batch size 512, a 60-step stopping budget and a 300-step Picard
horizon. Timing measurements used two warmups and ten measured rounds. No model
training was involved.

The tested machine was an Intel Core i9-14900K with Python 3.12.13,
PyTorch 2.10.0+cu128 on CPU and fp64 arithmetic. PyTorch used 24 threads;
NumPy/OpenBLAS used one thread. The pinned numerical package versions were used.

## Numerical results

| Quantity | Published | Replayed |
| --- | ---: | ---: |
| Test accuracy at step 300 | 98.19% | 98.19% |
| Mean Picard stopping index | 15.2159 | 15.2159 |
| Mean PR candidate stopping index | 5.1014 | 5.1014 |
| Mean explicit full-pair stopping index | 11.8407 | 11.8407 |
| Mean cached full-pair stopping index | 11.8407 | 11.8407 |
| Explicit/cached all-step decision disagreements | 0 | 0 |

All 22 trajectory arrays matched exactly. The generated trajectory file,
`mondeq_mnist10k_traces.npz`, also matched the published file byte for byte.
The comparison covered eight JSON
records, three CSV files and the data underlying both regenerated MNIST figures.
It included the angle census, finite-window checks, both endpoint studies and
the independent 70-digit spectral diagnostic.

There is one known labeling discrepancy in the frozen JSON, described below;
this statement does not imply that every JSON field or timing equals the archive.

## Timing observations

The new seconds differ from the paper's measurements, even on the same CPU
model and thread count. These are median seconds per complete test workload:

| Main experiment | Published seconds | Replayed seconds |
| --- | ---: | ---: |
| 300-step reference | 0.24627 | 0.33409 |
| Picard stopping test | 0.09669 | 0.17057 |
| PR candidate test | 0.05394 | 0.08803 |

The checker verifies the raw round counts, positive finite durations, medians,
quantiles, paired speedups, component sums and setup break-even arithmetic.
It does not require old seconds or runtime rankings. This run reproduces the
numerical stopping results; it does not reproduce the old wall-clock numbers.

## A mislabeled archive field

In the frozen `mondeq_full_pair_endpoint.json`, `aligned_radius_ratio` is
`0.5255078462373287`, which is actually the orthogonal value `1/(1+q)`.
The aligned value is `(1-q)/(1+q)`, about `0.05101569247465747`.
The original Python program already computes both correctly, so fresh output
contains the correct aligned value and an additional `orthogonal_radius_ratio`.

The new checker explicitly validates both formulas and records the difference.
The frozen archive is unchanged. These summary fields are not used in the
stopping-rule computation; the stopping indices above agree with the paper.

## What changed after review

The original `run_supplement.py --full` reruns several studies, retains two
endpoint records, then invokes a manuscript audit with old timing targets.
An actual run reached that audit and failed because setup took 0.23909 seconds
rather than the archived target of 0.14731 seconds. The old audit also had gaps
in its validation of newly generated timing arrays.

`reproduce_mnist.py` runs all seven MNIST programs from empty result directories
and applies a separate checker for fresh results. The release-tool test suite
contains 37 passing tests, including rejection of missing/forged timing evidence,
changed numerical results and attempts to overwrite existing outputs. A separate
missing-dataset run also returned failure and retained a failed report.

CI checks the tools, mathematical certificates and archived records. This full
checkpoint replay was run separately. Neither is a formal verification of every
analytic proof or of every floating-point operation in a trajectory.
