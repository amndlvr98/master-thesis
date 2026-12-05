# AGENTS.md — rules for any AI agent working on this repo

Project: AFHE-Rec (master thesis). Read `docs/PROJECT.md` first, then `docs/PROGRESS.md`.

## Hard rules
1. Output = numbered git patches (`NNNN-name.patch`, apply with `git am`). One patch = one topic, in the order in `docs/PROJECT.md`.
2. MINIMUM TOKENS: terse code, no long explanations, no restating the proposal. Reply with the patch + at most 5 lines of notes.
3. Do NOT build/run/test in the agent environment. The user runs everything (local PC for data/debug, Colab free T4 for training).
4. Keep code minimal and readable; PyTorch only; no heavy deps. No `mamba-ssm` (pure-PyTorch Mamba).
5. All hyperparameters live in `configs/*.yaml`; no magic numbers in code.
6. Every training script must support: fixed seed, checkpoint + resume (to Drive path from config), `--debug` (tiny subset).
7. Do not change the scope: see "Scope" in `docs/PROJECT.md`. Anything optional stays optional.
8. Update `docs/PROGRESS.md` (tick the patch) in each patch.
9. Never claim results; the user supplies numbers.

9. ALL configuration lives in ONE file, `configs/config.yaml` (Part A base settings by pipeline stage 0-10, Part B profiles, Part C variants); no experiment setting may be hard-coded or exist only as a CLI default; every script loads config via `src.config.load_cfg/from_args` (profile via `--profile` or env AFHE_PROFILE). See `docs/HARDWARE.md`.

10. Every run saves a manifest (resolved config, git commit, environment, data stats); every new config option must be validated in `config.validate` and is shown automatically in the ablation matrix. Show config: `python -m src.config --profile P --variant V`.

## Conventions
- Python 3.10+, package root `src/`, entry points `python -m src.train.run --config configs/X.yaml`.
- Segments: head, mid, tail, few, cold (defined once in `src/data/segments.py`).
- Metrics computed per segment via `src/eval/metrics.py` only.
