# Low-rank manuscript: current review revision

This is the current manuscript revision, dated 3 December 2026. Read
[the main paper](paper/manuscript.pdf) and [the supplement](paper/supplement.pdf).
The primary numerical evidence remains frozen at
[a171cfd](https://github.com/Ray16/PALM/tree/a171cfd0a3cc42feefa10b05a41c6eff1f80c5ff/publications/lowrank_2026).
This directory provides revised reporting; it does not relabel frozen results
as measurements of the latest development package.

The December extension preserves 150 predictive observations and the original
benchmark script in `evidence/`. Its historical assignments, realized fold counts,
models and complete producer environment were not saved. The reporting manifest
records that limitation and the input checksum. These are descriptive sensitivity
results; current revision does not establish prospective deployment validity.

Run `python tools/render_post_review.py --paper paper` from this directory to
validate the records and regenerate the per-dataset tables. Run `bash build.sh`
for a complete PDF build (Python 3, pdfLaTeX and BibTeX required). Tables report
per-dataset scores, sample SDs across five joint split/model seeds and paired
stratification changes; raw RMSE is never averaged across different targets.
Historical studies remain in their pinned releases and their supporting source
is retained, but they are not repeated in the active supplement.

The research companion is served by the existing app at `/static/method.html`.
Author declarations and final author scientific approval remain pending. This
is a research draft, not a journal submission.
