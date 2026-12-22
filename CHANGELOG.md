# Changelog

## 1.1.0 (2026-12-22)

- Add the `contraction_orbits` package: the exact bounds of Theorem 2 and the maps that attain them, a class certificate for fixed-point iterations, the certificate of Theorem 3 in standard-library fractions, and a NumPy reader for the released monDEQ.
- Add three examples: a first look at the bounds, the threshold certificate, and the comparison on 10,000 MNIST test images.
- Add a tour in pictures as a notebook, which also runs on Colab.
- Add `scripts/reproduce_mnist.py`, which reruns all seven MNIST programs from empty result folders and compares the results with the paper.
- Rename `artifact/` to `supplement/` and move the reproduction scripts to `scripts/`. The published files themselves are unchanged.
- Document a mislabeled field in one archived record (see the reproduction guide).
- Rewrite the README and the documentation.

## 1.0.0 (2026-11-10)

- Publish Code S1 and Data S1 of the paper with their original hashes, an entry point for the theorem checks, a verified download of the 64 MB trajectory archive, and automatic checks.
- Attach the original archives and Document S1 to the release.
