# Contraction orbit geometry

**Given one observed update and a contraction bound, how far can future iterates move in a chosen direction?**

Verification code, exact certificates, examples and numerical records for:

**[Directional Extremal Geometry of Nonlinear Contraction Orbits from One Observed Transition](https://doi.org/10.3390/math14203744)**

Ruian Lei, Yazhou Ren and Zenglin Xu · *Mathematics* **14**(20), 3744 (2026)

[![Verification](https://github.com/ryannL057/contraction-orbit-geometry/actions/workflows/verify.yml/badge.svg)](https://github.com/ryannL057/contraction-orbit-geometry/actions/workflows/verify.yml)
[![Paper DOI](https://img.shields.io/badge/DOI-10.3390%2Fmath14203744-blue)](https://doi.org/10.3390/math14203744)

The paper studies globally defined Euclidean contractions that share an observed
transition `F(u) = v` and a known Lipschitz upper bound `q < 1`. It gives sharp
directional displacement bounds in specified parameter ranges, identifies
attaining trajectories, and derives conditions that keep an affine margin
positive over a finite window or the entire future.

![A later iterate can cross a boundary; changing the direction changes the worst future step.](artifact/artifacts/fig_directional_geometry.png)

*From the paper's accompanying figure data: a later iterate can cross a boundary
that the first-future ball clears (left); changing the direction can make the
first, second or third future step the worst one (right).*

## Start here

Use **Python 3.12**. The mathematical checks need only SymPy and mpmath; they do
not use a GPU, model checkpoint, MNIST images or a network connection after setup.

```bash
git clone https://github.com/ryannL057/contraction-orbit-geometry.git
cd contraction-orbit-geometry
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/backward_bound.py
python reproduce.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it
with `.venv\Scripts\Activate.ps1` in PowerShell.

The example uses exact fractions with `q = 4/5`, `u = (0, 0)`, `v = (1, 0)` and
the margin `m(x) = x[0]`. The classical norm-only bound gives a lower margin of
`-3`; Theorem 3's directional bound gives `1/5`, certifying positivity at every
future iterate and at the fixed point. An explicit compatible map attains `1/5`.

`python reproduce.py` first checks the imported files against the published
manifest, then runs **105 theory regression tests** and the fixed symbolic,
rational and polynomial root-count checks. It does not search for certificates.
These computations check the supplied evidence; the remaining analytic arguments
are explained in the [theorem-to-verification map](artifact/THEOREM_VERIFICATION.md).

## Choose a task

| Goal | Command or entry point |
| --- | --- |
| Understand one directional guarantee | `python examples/backward_bound.py` |
| Verify the mathematical evidence | `python reproduce.py` |
| Check artifact file hashes only | `python reproduce.py verify` |
| Locate a theorem's certificate and proof | [THEOREM_VERIFICATION.md](artifact/THEOREM_VERIFICATION.md) |
| Audit the archived numerical studies | Follow the commands below |
| Recompute the numerical studies from external inputs | [Reproduction guide](docs/REPRODUCING.md#recompute-the-numerical-studies) |

### Audit the archived numerical studies

Install the original numerical dependencies, fetch the optional trajectory, and
run the supplied offline application audit:

```bash
python -m pip install -r requirements-full.txt
python fetch_data.py
python reproduce.py audit
```

The download is about **64 MB**. The downloader checks both the Data S1 archive
and the extracted trajectory against their recorded SHA-256 digests. It extracts
only the trajectory, preserves existing files, and skips the download when the
correct file is already present. A local copy of the original release asset can
also be used:

```bash
python fetch_data.py --archive /path/to/mathematics-4594306-data.zip
```

The archived audit needs no checkpoint or MNIST download. Recomputing the monDEQ
study requires the external checkpoint and dataset described in the
[reproduction guide](docs/REPRODUCING.md).

## What is preserved

`artifact/` contains the final Code S1 and Data S1 delivered on **15 October 2026**,
assembled at their original relative paths. Imported file contents are unchanged.
The Git checkout carries 141 of the original manifest's 142 files, plus the
manifest itself. The one omitted file is the large numerical trajectory, obtained
by `fetch_data.py`. All small mathematical certificates and figure data are
included in the checkout.

The [v1.0.0 release](https://github.com/ryannL057/contraction-orbit-geometry/releases/tag/v1.0.0)
also supplies the original Code S1 ZIP, Data S1 ZIP, Document S1 PDF and a checksum
list. [provenance.json](provenance.json) records their identities and the directory
changes; [rights and provenance](RIGHTS_AND_PROVENANCE.md) explains the license
scope and relationship to the publisher's supplement.

The publication's claims retain their stated ranges. In particular, the code does
not establish an all-angle, all-factor, all-future result. The monDEQ experiment
uses ordinary double-precision states and margins, with an enclosed operator
bound; it is not a fully interval-certified trajectory or a measured runtime
speedup from the directional window test.

## Cite the paper

If you use the results, certificates or code, please cite:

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

[CITATION.cff](CITATION.cff) sets the paper as the preferred citation. When exact
software provenance matters, also record the repository release or commit used.

## License and contributions

Author-owned Python code and new repository documentation are available under
the [MIT license](LICENSE). Published article and supplementary text, figures and
data retain their CC BY 4.0 attribution terms; see
[RIGHTS_AND_PROVENANCE.md](RIGHTS_AND_PROVENANCE.md).

For a reproducibility issue, open an issue with the command, Python/dependency
versions and complete error output. Improvements belong outside the frozen
`artifact/` snapshot; scientific corrections should identify the affected result
and appear in a new, documented version.
