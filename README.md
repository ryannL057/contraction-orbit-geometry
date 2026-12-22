# Contraction orbit geometry

[![Verify](https://github.com/ryannL057/contraction-orbit-geometry/actions/workflows/verify.yml/badge.svg)](https://github.com/ryannL057/contraction-orbit-geometry/actions/workflows/verify.yml)
[![Paper](https://img.shields.io/badge/DOI-10.3390%2Fmath14203744-blue)](https://doi.org/10.3390/math14203744)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ryannL057/contraction-orbit-geometry/blob/main/examples/tour.ipynb)

Code for **Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition**, *Mathematics* 2026, 14(20), 3744.

Ruian Lei, Yazhou Ren and Zenglin Xu

[Paper](https://doi.org/10.3390/math14203744) · [Supplementary PDF](https://github.com/ryannL057/contraction-orbit-geometry/releases/download/v1.0.0/mathematics-4594306-supplementary-material.pdf) · [Tour in pictures](examples/tour.ipynb) · [Results and their checks](docs/results.md) · [Use it on your own iteration](#use-it-on-your-own-iteration) · [Citation](#citation)

Many fixed-point iterations, including those inside some equilibrium networks, repeat one map *F* that multiplies every distance by at most a known *q* < 1. You have watched a single step, from *u* to *v* = *F*(*u*), and read a decision off *v*, such as a class label. Can the next few iterates still overturn it? If they provably cannot, the decision can be used at once and needs no new check until those iterates have run.

The textbook answer draws a ball around *v*: after *k* more steps the iterate has moved by at most *q* + *q*² + … + *q*ᵏ step lengths, in any direction. But *F* also has to agree with the step you saw. From the second iterate on, this excludes much of the ball, above all the part behind *v*. This paper computes exactly how far the next two or three iterates can move in each direction, that is, the largest component of their displacement along it.

![Left: the region that bounds the next three iterates, inside the larger classical ball. Right: share of MNIST test images certified at each iteration, with the exact bound ahead of the classical one.](docs/figures/overview.png)

*Left: q = 0.9. Whatever F is, the next three iterates stay in the blue region, the smallest convex set with this property. The gray path belongs to a contraction that goes back as far as the exact bound allows. Right: a public equilibrium network on the 10,000 MNIST test images.*

## Why turning back is limited

The ball compares each iterate only with the one before it. But *F* sent *u* to *v*, so every iterate also has to be compared with *u*. Suppose the next iterate *w* turns back toward *u*. Then *F*(*w*) must lie within *q*|*w* − *u*| of *v*, which is now a short distance. The closer an iterate comes to *u*, the closer the one after it stays to *v*.

For the values of *q* in the table below, no contraction, linear or not, goes further than the best rotation shrunk by *q*. This is Theorem 2. Put *u* at −1 and *v* at 0 in the complex plane. The map that turns the plane by an angle *θ*, shrinks it by *q* and sends *u* to *v* takes *v* in three steps to

> *q* e<sup>*iθ*</sup> + *q*² e<sup>2*iθ*</sup> + *q*³ e<sup>3*iθ*</sup>.

The radius of the ball, *q* + *q*² + *q*³, is the same sum without the turns. Which angle is best depends on the direction. The proof adds up distance inequalities between pairs of points, with weights chosen so that what remains is a sum of squares. Straight back, the result is

| Iterate | Largest move back | Proved for | At *q* = 0.9 | Radius of the ball |
| --- | --- | --- | --- | --- |
| next | *q* | every *q* | 0.900 | 0.900 |
| second | *q*² + 1/8 | *q* ≥ 1/2 | 0.935 | 1.710 |
| third | *q*²/2 + (9*q*² − 2)<sup>3/2</sup>/27 + 7/54 | *q* ≥ 4/5 | 0.985 | 2.439 |

The [tour](examples/tour.ipynb) shows this in pictures, and you can [run it on Colab](https://colab.research.google.com/github/ryannL057/contraction-orbit-geometry/blob/main/examples/tour.ipynb) without installing anything.

## Results

| Question | Answer | Run it |
| --- | --- | --- |
| How far can the next iterates move? | The exact maximum is known along every direction, two steps ahead when *q* ≥ 1/2 and three steps ahead when *q* ≥ 4/5 (Theorem 2). | `python examples/quickstart.py` |
| Can any later iterate turn back further than *q*, the most that the next one can? | Not while *q* ≤ *q*† ≈ 0.85317, where the third formula above reaches *q*. Beyond this value the third iterate can. The script rechecks every rational comparison in the proof without floating point (Theorem 3). | `python examples/threshold_certificate.py` |
| Does this help on a real network? | On a released equilibrium network ([monDEQ](https://github.com/locuslab/monotone_op_net)), the exact bound certifies the predicted class for the next three iterates earlier than the classical bound on 8,926 of 10,000 test images and never later. On average it needs 8.538 iterations instead of 9.435 (Section 6). | `python examples/mondeq_window.py` |

The results hold in every dimension from two up. Theorems 1, 4 and 5 treat smaller *q* and further directions; the [results index](docs/results.md) states all five and links each to its checks.

## Quick start

You need Python 3.10 or later. NumPy is the only dependency.

```bash
git clone https://github.com/ryannL057/contraction-orbit-geometry.git
cd contraction-orbit-geometry
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

```text
Observed step: u = (-1, 0) to v = (0, 0). Contraction constant: q = 0.9.
Largest move over the next three iterates, in units of the observed step:

  direction of the move     exact   classical
  onward                    2.439       2.439
  45 degrees off            2.327       2.439
  sideways                  2.008       2.439
  back                      0.985       2.439

The exact values cannot be improved. A contraction that turns back this far:
  iterate 1: (+0.217, -0.874)
  iterate 2: (-0.499, -1.252)
  iterate 3: (-0.985, -0.709)
  its third iterate is 0.985 behind v, and F(u) = v: True
```

The other two scripts reproduce the last two rows of the table:

- `threshold_certificate.py` repeats the rational comparisons in the proof of Theorem 3. The theorem is about every contraction and every later step, but one formula bounds all late steps together, so the comparisons fit into 11 exact checks.
- `mondeq_window.py` downloads the released weights and the MNIST test images (2 MB), runs the network with NumPy in under a minute on a CPU, and compares its counts with the published record.

<details>
<summary>What the two scripts print</summary>

```text
$ python examples/threshold_certificate.py
Theorem 3, for dimension two or higher. Against the observed step, no later iterate can
move further than the next one can, exactly when q is at most
q_dagger = 0.8531695..., a root of

  P(q) = 108 q^6 - 99 q^4 + 108 q^3 - 106 q^2 + 28 q - 3.

Bounds on the motion against the observed step, in units of its length:

  [ok] threshold:        P changes sign between 853/1000 and 2133/2500
  [ok] step 2:           at most q^2 + 1/8 <= q for 1/2 <= q <= 2133/2500
  [ok] step 3:           for q >= 4/5, at most q exactly when P(q) <= 0
  [ok] step 3:           the motion minus q grows from 4/5 on, so P has one root there
  [ok] step 3:           a rotation with q = 2133/2500 moves back by 213312746883/250000000000 > q
  [ok] step 4:           at most 21/25 for q <= 6/7, by a 5 x 5 certificate matrix
  [ok] steps 2, 3, ...:  at most q for q <= 2/3
  [ok] steps 3, 4, ...:  at most q for 2/3 <= q <= 4/5
  [ok] steps 4, 5, ...:  at most 44756052853201/56152343750000 < 4/5 for q <= 21/25
  [ok] steps 5, 6, ...:  at most 5848960573/7344356474 < 21/25 for q <= 6/7
  [ok] threshold:        q_dagger < 2133/2500 < 6/7, so these cases leave no gap

All 11 checks hold exactly, using fractions and no floating point.
```

```text
$ python examples/mondeq_window.py
...
monDEQ on 10,000 MNIST test images, contraction bound q = 0.902921159332
Iteration at which the class is first certified for the next 3 iterates:

  bound       mean   median
  exact      8.538        8
  classical  9.435        9

The exact bound is earlier on 8,926 images and later on 0.
Averaged over all images, it is 0.897 iterations earlier.
The class changed in 0 of the 374,618 certified windows that ended within this run.
The iteration counts match the published record.
```

</details>

## Use it on your own iteration

To add the package to another project, run `python -m pip install git+https://github.com/ryannL057/contraction-orbit-geometry`.

```python
import numpy as np
from contraction_orbits import class_is_certified

u, v = np.array([[-1.0, 0.0]]), np.array([[0.0, 0.0]])  # one row per input, v = F(u)
weight = np.array([[1.0, 0.0], [0.0, 0.0]])  # a state z has the scores weight @ z + bias
bias = np.array([1.0, 0.0])  # so class 0 wins while z[0] > -1

class_is_certified(u, v, weight, bias, q=0.9)  # [ True]
class_is_certified(u, v, weight, bias, q=0.9, bound="classical")  # [False]
```

An answer of `True` means that no contraction that agrees with the observed step can change the class of this input during the next three iterates. In this example the class changes only if the orbit turns back past *u*. Three steps cannot take it that far (0.985 < 1), but the ball does not show this (2.439 > 1).

The constant *q* has to be a proved Lipschitz bound of *F* in the Euclidean norm, and smaller than 1. For *z* ← σ(*Wz* + *x*) with ReLU or tanh, any upper bound on the spectral norm of *W* will do, and `proves_norm_bound(W, q)` in [`mondeq.py`](contraction_orbits/mondeq.py) can verify yours in exact arithmetic. The three-step bound is exact from *q* = 0.8 up; if yours is smaller, pass 0.8, or keep your own *q* and use `bound="classical"`. Both are valid, so a class that either of them certifies is safe. The guarantee is about the exact iteration: rounding inside *F*, or in the class scores of a later iterate, is not covered. Stop relying on it once your steps are as small as those errors.

For other linear quantities, `window_support(q, cosine, steps)` returns how far any of the next iterates can move against a unit vector *a*, in units of the observed step. Here `cosine` is the cosine of the angle between *a* and that step: 1 asks how far they can turn back, −1 how far they can carry on. `support` gives the value for a single iterate, and `worst_case_map` returns a contraction that attains it, up to rounding. [`supports.py`](contraction_orbits/supports.py) states the formula.

## Reproduce the paper

| What runs | Command | Time |
| --- | --- | --- |
| Certificates and identities behind all five theorems | `python scripts/verify_supplement.py` | 5 seconds |
| The archived experiment records as well | `python scripts/verify_supplement.py audit` | 20 seconds |
| All seven MNIST programs, from the released network | `python scripts/reproduce_mnist.py` | 6 to 10 minutes |

The first needs SymPy (`python -m pip install -e ".[paper]"`), the other two also PyTorch and a 64 MB download. The [reproduction guide](docs/reproduction.md) gives the steps and the outcome of our own reruns.

## What is in this repository

| Path | Contents |
| --- | --- |
| [`contraction_orbits/`](contraction_orbits) | The exact bounds, the threshold certificate and the network, in three short modules |
| [`examples/`](examples) | The three scripts in the results table and the [tour](examples/tour.ipynb) |
| [`supplement/`](supplement) | The paper's Code S1 and Data S1, unchanged: certificates, experiment programs and records, LaTeX sources. The [results index](docs/results.md) says which file supports which result. One 64 MB file is a separate download. |
| [`scripts/`](scripts) | Integrity checks and full reruns of the supplement |
| [`tests/`](tests) | Tests of the package and the scripts: `python -m pip install -e ".[dev]"`, then `python -m pytest` |
| [`docs/`](docs) | [Results index](docs/results.md), [reproduction guide](docs/reproduction.md), [provenance and licenses](docs/provenance.md) |

## Scope

The bounds hold for the Euclidean norm. An exact formula for every direction is still open two steps ahead when *q* < 1/2, three steps ahead when *q* < 4/5, and beyond three steps. The paper settles how far an orbit can turn back over its whole future only in the ranges of Theorems 3 to 5.

The network's *q* ≈ 0.903 lies outside those ranges, so its certificates cover three iterates at a time and are not a stopping rule. The bound on *q* is proved for the stored matrix, while the states are ordinary double-precision numbers. The experiment counts iterations and does not measure running time. On a network this small, one check takes far longer than one iteration.

## Citation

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

## License

The code is released under the [MIT license](LICENSE). The published text, figures and data keep the paper's CC BY 4.0 license ([details](docs/provenance.md)). The network's weights come from its authors' repository and are not included here.

Questions and bug reports are welcome as GitHub issues.
