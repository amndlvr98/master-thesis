# Configuration reference - ONE file: `configs/config.yaml`
Every setting of the project lives in that file, with a detailed comment on each option. This page is the map.
Inspect: `python -m src.config [--profile P] [--variant V] [--set k=v]` (resolved config grouped by stage) and `python -m src.config --list`.
Precedence (later wins): **Part A base settings < Part B profile < Part C variant < `--set section.option=value`**. Unknown option names or invalid
values stop immediately with a clear message. Quote list values in Git Bash: `--set "plm.text_fields=[title,description]"`.

## Part A: base settings, in pipeline order
| Stage | Block | Thesis | Used by | Main options | If you change it, re-run from |
|---|---|---|---|---|---|
| 0 | `seed` | reproducibility | all | base seed (cold-item choice, user shuffle) | split |
| 1 | `paths` | - | all | raw, proc, ckpt, results folders (profiles give each machine its own) | - |
| 2 | `hw` | - | embed, train, eval | device, threads, gpu_mem_fraction, amp, accum_steps, grad_ckpt, eval_batch_size | nothing |
| 3a | `data` (acquisition) | 4.1 | preprocess | category, kcore, user_sample_pct, max_users, max_lines | preprocess |
| 3b | `data` (protocol) | 4.2 | split, loaders | max_seq_len, cold_item_frac | split |
| 4 | `segments` | 4.2 | split, metrics | few_max, tail_max, mid_max | split |
| 5 | `plm` | 3.2 (L) | embed | name, text_fields, max_chars, labels, prefix, max_seq_length, normalize, batch_size, tag | embed |
| 6a-g | `model` | 3.2-3.5 | train, eval | sizes (emb_dim, d_f), Mamba, SASRec, LightGCN + collab_dropout, sem_in_seq, gate, use / fusion / pair_term | train |
| 7 | `train` | 3.6 / 4.5 | train.run | epochs, batch_size, lr, weight_decay, clip, n_neg, neg_mode, patience, eval_every | train |
| 8 | `eval` | 4.3 | train.run, eval.full_rank | k, n_neg_eval, seeds, full_n_test, full_batch_size, full_user_seed | evaluate |
| 9 | `experiments` | 4.4 | sweep, efficiency | sweep_variants, efficiency_variants, efficiency_batches | - |
| 10 | `report` | 4.6 / 5 | report, final_report | pairs, margin, n_boot | report |

Pipeline order of the re-run column: `preprocess -> split -> embed -> train -> evaluate -> report`.

## Part B: profiles (machine / data-size presets)
`quick`, `cpu`, `gtx950`, `colab`, and the modifier `full` (e.g. `--profile colab+full`). A profile is a list of `section.option: value`
overrides; it also gives the machine its own `data/proc_<profile>`, `results/<profile>`, `checkpoints/<profile>` folders. See `docs/HARDWARE.md`.

## Part C: variants (rows of the ablation matrix)
`{model: <sasrec|mamba|lightgcn|afhe>, set: {section.option: value}}`, grouped: C1 baselines, C2 evidence-stream ablations, C3 design checks,
C4 collaborative-dropout curve, C5 item-text ablations, C6 sentence-transformer ablations. Add one line to define a new variant.

## Where things end up
Embeddings are cached per (model, text settings): `sem_<model>_<fields>_<hash>.npy` + `.json` in the profile's proc folder (`sweep` creates missing ones
for `afhe*` variants). Outputs per profile: `results/<profile>/` with `<run>.json` (metrics, history, manifest), `manifests/`, `logs/`, CSVs, PNGs and
**`REPORT.md`** (`python -m src.eval.final_report`).
