# Thesis workspace (Markdown, pandoc-ready)
Chapters `00_abstract.md` ... `08_references.md` are drafts written for the earlier pipeline; `{{...}}` = number to fill, `TODO` = text to write.
**Numbers come from the database:** `python -m afhe report --markdown thesis/tables.md` writes every table of the report as Markdown (copy them into Chapter 5);
the browser report (`python -m afhe report`) and `--export report.html` give the figures. `RESULTS_MAP.md` says which part of the report answers which question.

Text that must be updated to match the implementation:
- Method (Ch. 3): sequence backbone is **SASRec** (not Mamba); scoring is score-level fusion of gated branch scores; the accuracy-only model `afhe_acc` is an additional model.
- Experiments (Ch. 4): evaluation is **full ranking only** (no sampled negatives); endpoints P1-P4 and ACC1-ACC3 with Holm correction; tuning is an equal-budget random search; five seeds in the final runs.
- Limitations: Mamba is not used; results come from a user-subsampled dataset.
Pandoc: `pandoc thesis/0*.md -o thesis.docx --toc --number-sections`. Verify every reference in `08_references.md`.
