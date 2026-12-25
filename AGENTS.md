# AGENTS.md - rules for any AI assistant working on this repo

Spec: `docs/PROPOSAL.md` (the thesis, version 3). Code: package `afhe/`, one module per stage, numbered like the thesis procedure (`s4_models/` and `s8_stats/` are packages: models = blocks, experts, fusion, joint, baselines; stats = inference, evidence, tester, endpoints, hypotheses, descriptive; `constants.py` holds the segment ids and expert letters):
`s1_data` -> `s2_protocol` -> `s3_embed` -> models + `s5_train` -> `s6_eval` -> `s7_analyze` -> `s8_stats` -> `s9_report`. CLI: `python -m afhe <command>`.

## Rules
1. Deliver changes as numbered git patches (`git am`); minimum tokens, minimum code; no duplicated logic; comments explain WHY and cite the thesis section.
2. All configuration lives in `configs/config.yaml` (Part A stage settings, Part B profiles, Part B2 presets, Part C variants). Nothing experiment-related is hard-coded or CLI-only.
3. All results, logs, data, models and statistics live in the SQLite database (`afhe/db.py`); no CSV/JSON/PNG/npz result files. Schema changes = new entry in `MIGRATIONS`.
4. Stages are idempotent (input hash), fail fast with clear messages, and take `(cfg, db, log)`; no globals. Statistics are pure functions.
5. Logging: one informative line per event via `afhe/log.py`; never dump configs (they are snapshotted in the database).
6. Every stage must be covered by `python -m afhe selftest` (synthetic data, no download). Do not claim results that were not computed.
7. The sequence backbone is SASRec (GRU optional). `afhe_acc` (family acc) is accuracy-only: no cold-start / long-tail components. `afhe` (family afhe) is trained in the three stages of thesis 7.9 (`train.scheme: staged`); the joint gated model of the preliminary study is family `proto`.
8. Never use behaviour-derived item fields (ratings, also-bought) as item text (thesis 6.5).
9. A long job is a tree of resumable steps (`afhe/checkpoint.py`, keys `run/step/substep`): every step saves its state after each epoch (and every `fuse.checkpoint_every` batches for the gate), a finished step is skipped on restart, the randomness of an epoch is a function of (seed, epoch). New long steps follow this pattern.
9b. `python -m pytest -q` (tests/, needs `pip install -r requirements-dev.txt`) must pass next to `python -m afhe selftest`; new pure functions get a test.
10. Every comparison reads seed-level, per-user ranks from the database (two-level, item-clustered bootstrap; thesis 7.15). The operating point gamma* and every strongest-baseline choice use VALIDATION only.
