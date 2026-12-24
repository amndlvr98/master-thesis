# AFHE-Rec tutorial

Everything runs through one command, `python -m afhe <command>`, reads one config file (`configs/config.yaml`) and stores **all** data, logs, models and
results in one SQLite database per profile (`results/<profile>/afhe.db`). The specification is `docs/PROPOSAL.md`; the code is the package `afhe/`, one
module per stage.

| Stage | Command | Module | Thesis | Result stored in the database |
|---|---|---|---|---|
| 1 | `data` | `s1_data` | 6.1, 6.5 | users, items with text, interactions |
| 2 | `protocol` | `s2_protocol` | 6.2-6.4 | cold-item roles, training counts, segments |
| 3 | `embed` | `s3_embed` | 7.3 | text embeddings, token counts |
| 4-5 | `tune`, `train` | `s4_models/`, `s5_train`, `s5_fuse` | 7.4-7.11, 7.9 | tuning trials, best hyper-parameters, runs, epochs, model weights |
| 6 | `eval` | `s6_eval` | 7.12-7.13 | per-user ranks, metrics per segment, exposure |
| 7 | `analyze` | `s7_analyze` | 7.15 | gate statistics, efficiency |
| 8 | `stats` | `s8_stats` | 7.14 | endpoints P1-P4 and ACC1-ACC3, hypotheses H1-H7, ablation deltas |
| 9 | `report` | `s9_report` | - | (reads everything) the browser report |

## 1. Setup
```bash
pip install -r requirements.txt
python -m afhe doctor          # Python, packages, CUDA, raw files, database path
python -m afhe selftest        # whole pipeline on synthetic data, about a minute, no download
```
Put the Amazon Electronics files in `data/raw/`: `Electronics.jsonl.gz` and `meta_Electronics.jsonl.gz` (`.jsonl` also works).
`selftest` must end with `SELFTEST OK` (it trains every model family for two epochs, restores stored models and runs the statistics).

## 2. Configuration (one file)
`configs/config.yaml`: Part A = stage settings in pipeline order (each block says what it controls), Part B = profiles (`cpu`, `colab`, `quick`, `selftest`, modifier `main`),
Part C = variants (baselines, AFHE-Rec `afhe`, its ablations G/R/E/X/F, the accuracy model `afhe_acc` and its AO ablations); Part B2 = presets that variants share (`use: [staged]`).
Precedence: file < `--profile` < `--variant` < `--set section.option=value`.
```bash
python -m afhe config --profile cpu --variant afhe_acc        # resolved configuration
python -m afhe tune --profile cpu --set "tune.trials=2" "train.seeds=[1]"
```
A misspelt option or an invalid value stops immediately with a message. Use the same `--profile` for every command of one experiment: it selects the database.

## 3. Running the pipeline
```bash
python -m afhe prepare --profile cpu     # stages 1-3 (reads the 6.5 GB review file once, then a cached sample is reused)
python -m afhe status  --profile cpu     # what is done / stale / pending, durations
python -m afhe tune    --profile cpu     # equal-budget random search per model on validation
python -m afhe train   --profile cpu     # every variant x seed with its tuned hyper-parameters
python -m afhe eval    --profile cpu     # full ranking of every final run
python -m afhe analyze --profile cpu     # gate analysis + efficiency
python -m afhe stats   --profile cpu     # endpoints, hypotheses, ablation deltas
python -m afhe report  --profile cpu     # browser report
```
- Every stage is **idempotent**: finished work with the same inputs is skipped; changing an early stage marks later stages `stale` in `status`. `--force` redoes a stage.
- `--variant NAME` restricts `tune` / `train` to one model, e.g. `python -m afhe train --variant afhe_acc`.
- Long computations show progress bars with elapsed time and ETA; each epoch logs the time spent and the most time that can remain (early stopping may end sooner).
- After the protocol stage check the segment table it prints (items and test targets per segment). Few and Cold need a few hundred test targets for per-segment results to mean anything;
  adjust `data.user_sample_pct`, `data.max_users` or `protocol.segments` and rerun from stage 1 or 2 if not.

## 4. The models
Backbone: SASRec. One network class covers all learned models; they differ by branches, gate, fusion, item representation and training scheme (config Part C).
- **Baselines:** `popularity`, `knn` (training-free semantic kNN), `prior` (content-predicted popularity), `gru4rec`/`gru4rec_text`, `sasrec`/`sasrec_text` (ID + text input), `lightgcn`,
  `content_only`, `concat_fusion` (F0), `f2_additive`, `f4_concat_avail`. Their dot-product scoring is the default (`model.seq_score`). Stage 6 also evaluates selected baselines with a
  prior / cold-offset / count-penalty term tuned on validation (`+P`, `+C`, `+B` views, `eval.adjust`), so a gain of AFHE is not credited to the prior.
- **AFHE-Rec** (`afhe`, A0; thesis version 3): `train.scheme: staged`. Stage 1 trains the semantic (S), sequential (Q) and collaborative (C, leak-free LightGCN with self-loops) experts and
  the popularity prior on the shrinkage item representation e = mu(text) + lambda * residual, each with its own full-softmax loss, once for the base split and once per item-blocked fold.
  Stage 2 trains the availability-masked, calibrated, reliability-aware gate on out-of-fold scores (`fuse.*`). Stage 3 (in `eval`) picks the prior strength gamma* on validation.
  Ablations: `g1`-`g8` (gate), `r1`/`r2` (representation), `e1`-`e5` (components, prior, graph), `x1` (GRU), fusion families `f6`, `f13` (stacking), `f14` (RRF).
- **proto**: the gated prototype of the preliminary study (joint training, simulated cold start), kept as a baseline.
- **Accuracy model** (`afhe_acc`): the same three evidences only to raise overall accuracy (user gate, full softmax, no cold-start or prior components, tuned on warm validation NDCG@10).
  `ao*` / `acc_*` variants are the accuracy-track ablations.
Baselines and AFHE get the same tuning budget (`tune.trials` per tuned model, validation only); ablations reuse AFHE's tuned values; options a variant pins are never overridden.
`python -m afhe train` runs 1 + `fuse.folds` expert trainings per staged run: use `fuse.folds: 3` on slow hardware.

## 4b. Beyond the main run
- **Profiles for data sets and protocols:** `dataset_b` (second Amazon 2023 category), `dataset_r` (Beauty 5-core, reproduction check D0), `dataset_c_hm` (H&M, CSV source), `split_s2` / `split_s3`
  (temporal protocols), `accuracy` (S0, no cold items, NDCG@10 selection), `accuracy_future` (future-window precision). Combine them: `--profile cpu+main+dataset_b`. Each combination has its own database.
- **Diagnostic phase:** after `train` and `eval`, `python -m afhe diagnose` checks the implementation (D0-D8). A new claim is made only when D0-D3 pass.
- **Confirmatory discipline:** `python -m afhe freeze [--tag]` writes the manifest before the confirmatory runs, `python -m afhe deviation "change" --reason "why"` logs every later change,
  `python -m afhe train --tier core` trains only the core experiments, `python -m afhe synthesis --profiles A,B,C` compares data sets.
- **Long runs on Colab:** `docs/colab-database-safety.md` (verified database snapshots to Drive, `python -m afhe restore`, `scripts/colab_resume.py`, what each step loses at most when the session dies).
- **Status of the implementation:** `docs/IMPLEMENTATION_STATUS.md` lists what follows the thesis, what is simplified and what is missing.

## 5. Reading the results
`python -m afhe report` opens a page on localhost (refresh after new runs). Sections: Summary (forest plot of the endpoints, hypotheses), Pipeline (stage status and a checklist computed from the
database), Data, Results (NDCG@10 per segment, other metrics, exposure), Evidence (all tests), Ablations, Operating point (gamma*, dominance, warm-up curve), Gate, Training, Efficiency, Models, Logs, Configuration.
- **P1** Sparse Recall@50 and **P2** Cold Recall@20 in the cold-only pool: AFHE at gamma* better than the strongest baseline (superiority). **P4** routing regret of the learned gate lower than
  that of the count-rule gate. Holm over P1, P2, P4. **P3** overall and warm-macro NDCG@10 not worse than the strongest baseline by more than `stats.delta_rel` (intersection-union, both at alpha).
- **ACC1-ACC3**: `afhe_acc` against the strongest baseline (overall NDCG@10, Recall@10) and against SASRec, Holm over the three. Ablation deltas are exploratory (Benjamini-Hochberg).
- The strongest baseline and gamma* are chosen on **validation**, never on test. Inference is a two-level bootstrap (seeds, then users; item clusters for segment endpoints), paired across models.
- H1-H23: the computable ones are tested from the same arrays; the others are listed as "not computed" with the reason (other data sets, extended studies).
- With one held-out item per user, Recall@K = HR@K and Precision@K = Recall@K / K.
Other outputs: `python -m afhe report --export report.html` (one file), `--markdown tables.md` (tables for the thesis).

## 6. The database
Open it with any SQLite tool or Python: `sqlite3 results/cpu/afhe.db`.
`config` (snapshots) | `stage` (status, hash, duration, info) | `log` | `users`, `items`, `interactions` | `embeddings` | `runs`, `epochs`, `models` (weights), `best_hp` |
`ranks`, `metrics` | `gate`, `gate_items`, `efficiency` | `tests`, `hypotheses`.
Example: `SELECT variant, AVG(value) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE segment='sparse' AND metric='ndcg@10' GROUP BY variant;`
Load a stored model: see the Models section of the report (`afhe.s5_train.restore`).

## 7. Colab or another GPU machine
Prepare the data locally (stages 1-3), copy `results/<profile>/afhe.db` to the other machine (or Drive), and run the heavy stages there against that file:
`python -m afhe tune --profile cpu --set paths.db_dir=/content/drive/MyDrive/afhe compute.device=cuda`, then `train`, `eval`, `analyze`, `stats`. Copy the database back and run `report` locally.

## 8. Troubleshooting
| Symptom | Fix |
|---|---|
| `no data left after filtering` | raise `data.user_sample_pct` (and check `data.kcore`) |
| fewer users than `data.max_users` | raise `data.user_sample_pct` |
| `stage 'embed' is not done` | `python -m afhe prepare` |
| CUDA warning, runs on CPU | CPU-only PyTorch build; install a CUDA build or use the `cpu` profile |
| `stale` in `status` | an earlier stage was re-run; run the later stages again |
| a crash (segmentation fault, out of memory) during `tune` / `train` | run the same command again: finished trials and runs are kept; each job runs in its own process, is retried and continues from its last epoch checkpoint; `faulthandler` prints where it died |
| tuning or training too slow | fewer `tune.trials`, fewer `train.seeds`, smaller `train.epochs`, smaller `protocol.max_seq_len` |
| out of memory in `eval` / `analyze` | lower `eval.batch_users`, set `eval.n_test_users` |
