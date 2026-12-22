# Provenance and licenses

## Source

`supplement/` holds Code S1 and Data S1 of the paper as delivered to the journal on 15 October 2026. The publisher distributes the same files with the [article](https://doi.org/10.3390/math14203744), repackaged in one ZIP. The original ZIP files and the supplementary PDF (Document S1) are attached to [release v1.0.0](https://github.com/ryannL057/contraction-orbit-geometry/releases/tag/v1.0.0).

No file content was changed. Three things differ from the ZIP files:

- the top-level folder is called `supplement/`;
- the files of Data S1 already sit at their original relative paths inside it, so nothing has to be extracted;
- the 64 MB archive of monDEQ trajectories is a release download, not a file in Git.

[`scripts/provenance.json`](../scripts/provenance.json) records the size and SHA-256 digest of each ZIP file, and `python scripts/verify_supplement.py files` checks every file in `supplement/`. Everything outside `supplement/` was written for this repository and adds no new scientific claim.

## Licenses

| Material | License |
| --- | --- |
| Python code, in `supplement/` and elsewhere, and this repository's documentation | [MIT](../LICENSE) |
| The paper's text, LaTeX sources, figures and data in `supplement/` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as published |

To reuse the published material, cite Lei, Ren and Xu (2026) with the article's DOI and say what you changed.

## External inputs

The monDEQ experiments use `mnist_fc_model_trained.pt` from [locuslab/monotone_op_net](https://github.com/locuslab/monotone_op_net) at commit `6c224c4`, and the MNIST images. Neither is included here. The programs download them from their original sources and check their digests.
