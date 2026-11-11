# Rights and provenance

## Source publication

Ruian Lei, Yazhou Ren and Zenglin Xu. *Directional Extremal Geometry of Nonlinear
Contraction Orbits from One Observed Transition*. Mathematics 2026, 14(20), 3744.
DOI: [10.3390/math14203744](https://doi.org/10.3390/math14203744).

The baseline is the final Code S1 and Data S1 delivery dated 2026-10-15. The release
attaches those original ZIP files and Document S1. Their sizes and SHA-256 digests
are in [provenance.json](provenance.json). The publisher distributes the materials
through the [article supplement](https://mdpi-res.com/d_attachment/mathematics/mathematics-14-03744/article_deploy/mathematics-14-03744-s001.zip).

The publisher's outer packaging differs from the authors' delivery ZIPs. The
2026-10-20 comparison found the same 100 Code S1 files and 43 Data S1 files after
normalizing the enclosing directories and expanding the nested data archives.
The archive digests in this repository identify the original author delivery,
not the publisher's differently packaged outer ZIP.

## Changes made for this repository

- The Code S1 enclosing directory is named `artifact/`.
- Data S1 is assembled inside it so `artifacts/`, `figs/` and the scripts have
  their original relative locations. No nested-archive extraction is required
  for a Git checkout.
- The 64,316,277-byte trajectory is omitted from Git and supplied through the
  original Data S1 ZIP attached to v1.0.0. `fetch_data.py` extracts only that file
  after checking archive and member hashes.
- All 143 imported file contents are unchanged: 142 manifest entries and the
  original manifest. The preserved inner README describes the original ZIP
  workflow; the repository's outer README documents the Git workflow.
- New files outside `artifact/` provide onboarding, verification, an isolated
  MNIST replay, a rational illustration of Theorem 3, citation metadata and CI. They introduce no new
  scientific claim and do not replace the original proof-verification programs.

`reproduce.py` checks the original manifest's digest, then the included files.
It explicitly reports the optional absent trajectory and requires it for an
application audit. A plain Git checkout verifies 141 original files; after
installing the trajectory it verifies all 142.

## Licenses and attribution

The [MIT license](LICENSE) applies to the author-owned Python code, including
the Python verification and reproduction scripts in `artifact/`, and to the new
repository documentation and configuration.

The published article and its supplementary prose, LaTeX source, figures and
research data retain their [Creative Commons Attribution 4.0 International
license](https://creativecommons.org/licenses/by/4.0/). Attribute Lei, Ren and Xu
(2026), the article DOI, and the original publication in *Mathematics* (MDPI),
and identify changes when adapting that material. This is consistent with the
publisher's [open-access policy](https://www.mdpi.com/openaccess). The software
license does not replace those publication terms.

The bibliography describes other authors' works; this repository grants no rights
to those works. Python dependencies retain their respective upstream licenses.

## External model and dataset

The optional monDEQ replay uses the checkpoint
`mnist_fc_model_trained.pt` from
[locuslab/monotone_op_net](https://github.com/locuslab/monotone_op_net), as identified
in the article and original supplement. Neither the upstream source repository
nor that checkpoint is included here or relicensed by this repository. The
checkpoint SHA-256 digest is
`3297f30ef04a1c03de09af0b41f097ab72a3fe1d65810a182b54882c88a6e0f2`.

MNIST images are also not redistributed. The archived trajectories and summaries
are the study's published numerical records, not the underlying image dataset.
Recomputing from external inputs uses the original sources and their terms;
see [the original supplement manifest](artifact/SUPPLEMENT_MANIFEST.md).
