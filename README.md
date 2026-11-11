# Contraction orbit geometry

[![Verification](https://github.com/ryannL057/contraction-orbit-geometry/actions/workflows/verify.yml/badge.svg)](https://github.com/ryannL057/contraction-orbit-geometry/actions/workflows/verify.yml)
[![Paper DOI](https://img.shields.io/badge/DOI-10.3390%2Fmath14203744-blue)](https://doi.org/10.3390/math14203744)

An iterative map has taken one step, `u -> v`, and we know a contraction bound
`q < 1`. How far can the rest of the trajectory move in a particular direction?
We study this question and use the resulting bounds to decide when an affine
margin will stay positive at later iterates.

This is the code for **[Directional Extremal Geometry of Nonlinear Contraction
Orbits from One Observed Transition](https://doi.org/10.3390/math14203744)**,
by Ruian Lei, Yazhou Ren and Zenglin Xu, published in *Mathematics* (2026).

![A later iterate crosses a boundary, and the direction determines which future step is worst.](artifact/artifacts/fig_directional_geometry.png)

*A later iterate can cross a boundary that the first-future ball clears (left).
Even at the same contraction bound, a change of direction can make step 1, 2 or 3
the worst one (right).*

## Getting started

Use Python 3.12. The example and mathematical checks run on a CPU; the only
packages needed for those checks are SymPy and mpmath.

```bash
git clone https://github.com/ryannL057/contraction-orbit-geometry.git
cd contraction-orbit-geometry
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/backward_bound.py
```

The example starts with `u = (0, 0)`, `v = (1, 0)` and `q = 4/5`. We want to know
whether the first coordinate stays positive. It computes two lower bounds:

```text
Classical norm-only lower bound: -3
Directional all-future lower bound (Theorem 3): 1/5
```

The positive directional bound settles the question for every compatible global
Euclidean contraction in dimension at least two. The script also shows a map that
attains `1/5` at its first future step. All calculations in this example use exact
fractions.

## Checking the results

To run the paper's symbolic and rational certificate checks:

```bash
python reproduce.py
```

These checks use the certificates supplied with the paper and run without a model
or dataset download. The [verification guide](artifact/THEOREM_VERIFICATION.md)
connects each result to its code and proof, including the parameter ranges and
analytic arguments that the scripts do not check.

To check the archived value-iteration and monDEQ results, download Data S1
(about 64 MB) from the [release](https://github.com/ryannL057/contraction-orbit-geometry/releases/tag/v1.0.0),
then install the numerical dependencies and point the installer at your download:

```bash
python -m pip install -r requirements-full.txt
python fetch_data.py --archive /path/to/mathematics-4594306-data.zip
python reproduce.py audit
```

The [reproduction guide](docs/REPRODUCING.md) also covers command-line downloads,
including authenticated access while the repository is private.

To rerun the MNIST experiments from the original checkpoint and dataset, use
`reproduce_mnist.py` as described in that guide. It runs all seven MNIST programs
in a new directory, compares the numerical outputs with the paper, and checks the
new timing measurements. It leaves the published files intact.
See the [completed reproduction check](docs/MNIST_REPRODUCTION.md) for results,
timing differences and a documented label discrepancy in the original archive.

## Citation

If you use the results or code in your research, please cite the paper:

```bibtex
@article{lei2026directional,
  title   = {Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition},
  author  = {Lei, Ruian and Ren, Yazhou and Xu, Zenglin},
  journal = {Mathematics},
  year    = {2026},
  volume  = {14},
  number  = {20},
  pages   = {3744},
  doi     = {10.3390/math14203744}
}
```

## License and questions

The Python code is available under the [MIT license](LICENSE). Published text,
figures and data retain their CC BY 4.0 terms; see
[rights and provenance](RIGHTS_AND_PROVENANCE.md) for details.

If something does not run as expected, please open an issue with the command,
your Python version and the error output.
