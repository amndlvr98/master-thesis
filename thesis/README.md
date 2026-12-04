# Thesis workspace (Markdown, pandoc-ready)
Chapters `00_abstract.md` ... `08_references.md` are pre-filled from the proposal. `{{...}}` = number/result to fill; `TODO` = text to write.
Result tables are NOT typed by hand: chapter files contain `<!-- include: generated/<file>.md -->` markers.

Workflow after experiments (same profile as the runs):
```
python -m src.eval.report ; python -m src.eval.report --ci ; python -m src.eval.report --tradeoff   # + --full variants
python -m src.eval.export_md --build          # results/*.csv|png -> thesis/generated, thesis/figures, thesis/thesis_full.md
pandoc thesis/thesis_full.md -o thesis.docx --toc --number-sections        # or -o thesis.pdf (needs LaTeX)
```
`RESULTS_MAP.md` lists which command/file answers which research question or hypothesis.
Rules: never write a result into the text that is not in a generated table; report deviations from the proposal (Ch. 3.7); verify every reference (Ch. 8) before submission.
