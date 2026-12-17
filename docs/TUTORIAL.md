# AFHE-Rec tutorial

Everything runs through one command, `python -m afhe <command>`, reads one config file (`configs/config.yaml`) and stores **all** data, logs, models and
results in one SQLite database per profile (`results/<profile>/afhe.db`). The specification is `docs/PROPOSAL.md`; the code is the package `afhe/`, one
module per stage.

| Stage | Command | Module | Thesis | Result stored in the database |
|---|---|---|---|---|
| 1 | `data` | `s1_data` | 6.1, 6.5 | users, items with text, interactions |
| 2 | `protocol` | `s2_protocol` | 6.2-6.4 | cold-item roles, training counts, segments |
| 3 | `embed` | `s3_embed` | 7.3 | text embeddings, token counts |
| 4-5 | `tune`, `train` | `s4_models`, `s5_train` | 7.4-7.11, 7.9 | tuning trials, best hyper-parameters, runs, epochs, model weights |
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
Part C = variants (baselines, AFHE-Rec, ablations A1-A13, the accuracy model `afhe_acc` and its ablations).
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
Backbone: SASRec. One network covers all learned models; they differ by branches, gate, fusion and training objective (config Part C).
- **Baselines:** `popularity`, `gru4rec`, `sasrec`, `sasrec_text` (SASRec with ID + text input), `lightgcn`, `content_only` (text only, no IDs), `concat_fusion`.
- **AFHE-Rec** (`afhe`, A0): semantic, sequential and collaborative branch scores combined by a content-aware gate, simulated cold start, auxiliary losses. Built for sparse and cold items.
  Ablations `a1_count_gate` ... `a13_df128`; `a8_fixed_weights` and `a9_rule_gate` are also the fixed-weight and count-rule baselines.
- **Accuracy model** (`afhe_acc`): the same three evidences, but only to raise overall accuracy: one gate weight vector per user, full-softmax loss, no cold-start or long-tail components,
  tuned on warm validation NDCG@10. Ablations `acc_no_text`, `acc_no_graph`, `acc_equal_gate` show which evidence helps.
Baselines and AFHE get the same tuning budget (`tune.trials` per model, validation only); ablations reuse AFHE's tuned values; options a variant pins are never overridden.

## 5. Reading the results
`python -m afhe report` opens a page on localhost (refresh after new runs). Sections: Summary (forest plot of the endpoints, hypotheses), Pipeline (stage status and a checklist computed from the
database), Data, Results (NDCG@10 per segment, other metrics, exposure), Evidence (all tests), Ablations, Gate, Training, Efficiency, Models, Logs, Configuration.
- **P1** Sparse NDCG@10 and **P2** Cold NDCG@10: AFHE better than the best baseline (superiority). **P3** overall NDCG@10 not worse than the best baseline by more than the margin
  `stats.delta_rel` (non-inferiority). Holm correction over P1-P3. **P4** Spearman correlation between log(1+n_i) and the semantic gate weight.
- **ACC1-ACC3**: `afhe_acc` against the best baseline (overall NDCG@10, Recall@10) and against SASRec, Holm over the three.
- The best baseline is chosen on **validation**, never on test. Inference is a paired bootstrap over test users on per-user metrics averaged over seeds.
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
