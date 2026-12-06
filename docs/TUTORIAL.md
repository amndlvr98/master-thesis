# AFHE-Rec Tutorial: configure, run, work on, and read the results

This tutorial walks through the whole project from an empty machine to the final thesis tables. Every command was written for **Git Bash on Windows** (works on Linux/macOS too). Numbers in sample outputs marked *illustrative* are placeholders, not real results.

Contents: 1 Mental model · 2 Setup · 3 Project layout · 4 Configuration · 5 Data pipeline · 6 Models and variants · 7 Training · 8 Experiments · 9 Evaluation · 10 Analysis tools · 11 Results and reports · 12 Colab · 13 Working on the code · 14 Thesis writing · 15 Troubleshooting · 16 Schedule · 17 Cheat sheet · 18 Glossary

---

## 1. Mental model

**Question of the thesis:** can adaptively weighting three kinds of evidence per candidate item improve recommendations for *low-interaction and new items* without hurting overall accuracy?

```
raw Amazon files ──preprocess──> interactions.csv + items.csv + items_meta.jsonl
        └─split──> split.pkl  (train/val/test, cold items, item segments)
        └─embed──> sem_<tag>.npy (frozen sentence-transformer item vectors)
                     │
   train.run / train.sweep  ──> checkpoints/  +  results/<profile>/<run>.json (+ logs, manifests)
                     │
   eval.full_rank / gate_* / efficiency  ──> more CSV/PNG/JSON in results/<profile>/
                     │
   eval.report / eval.final_report  ──> REPORT.md, summary.csv, ci.csv, ablation_matrix.csv, plots
                     │
   eval.export_md --build  ──> thesis/thesis_full.md  ──pandoc──> thesis.docx
```
**Three evidence streams** (the "heterogeneous evidence"):
- **L (semantic):** what the item *is*: a frozen sentence-transformer embedding of its text (title, categories, ...). Works for brand-new items.
- **M (sequential):** what the user wants *now*: a Mamba encoder over the user's item history.
- **G (collaborative):** what interaction structure says: LightGCN embeddings; **zero for cold items**.

A small **gate** network looks at the three vectors plus availability features (how many interactions the item has, ...) and outputs weights `g_L, g_M, g_G` **per candidate**. Items with little graph evidence should get more weight on L/M. Everything else in the project exists to test that claim fairly.

**Key vocabulary:** *segment* = item group by training-interaction count (head, mid, tail, few, cold); *cold item* = held out from training entirely; *variant* = a named experiment configuration (Part C of `configs/config.yaml`); *profile* = a hardware/data-size preset (Part B of `configs/config.yaml`); *run* = one variant with one seed.

---

## 2. Setup

### 2.1 Environment
```bash
python --version                      # 3.10+ (3.13 works in your setup)
pip install -r requirements.txt       # torch numpy pandas pyyaml scipy scikit-learn sentence-transformers tqdm matplotlib
```
GPU check (important for the GTX 950):
```bash
python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```
`False` means a CPU-only PyTorch build (install a CUDA build from pytorch.org). The GTX 950 is Maxwell (`sm_52`); if your build's arch list lacks `sm_52` the GPU cannot be used: use the `cpu` profile locally and Colab for heavy runs.

### 2.2 Repository and patches
All code arrived as numbered patches. Keep them in `patches/` (ignored by git) and apply in order:
```bash
git checkout feature/afhe-rec-implementation
git am patches/0021-tutorial.patch          # one patch; or several: git am patches/0016-*.patch patches/0017-*.patch
git log --oneline | head                    # one commit per patch
```
If `git am` stops with an error: `git am --abort`, read the message, fix, retry. A stale session ("You are in the middle of an am session") is cleared with `rm -rf .git/rebase-apply` (does not touch your commits). `docs/PROGRESS.md` tells you which patches exist.

### 2.3 Raw data
Download the Amazon Reviews 2023 *Electronics* files (Hugging Face dataset `McAuley-Lab/Amazon-Reviews-2023`: `review_categories/` and `meta_categories/`) into `data/raw/`:
```
data/raw/Electronics.jsonl.gz          (reviews, ~6.5 GB)
data/raw/meta_Electronics.jsonl.gz     (item metadata, ~1.3 GB)
```
`.jsonl` and `.gz` are both accepted; the script finds the files by name (reviews = contains "Electronics", meta = starts with "meta").

---

## 3. Project layout
```
configs/   config.yaml  THE ONE config file: Part A base settings (stages 0-10), Part B profiles, Part C variants
src/
  config.py        load/merge/validate config, `python -m src.config` prints the resolved config
  log.py           console+file logging, timed steps         manifest.py   run manifest (config, git, env, data stats)
  data/            preprocess.py split.py embed.py loaders.py segments.py text.py
  models/          sasrec.py mamba.py lightgcn.py afhe.py baselines.py   (registry in __init__.py: build())
  train/           run.py (one run)  sweep.py (many runs)
  eval/            metrics.py full_rank.py report.py final_report.py gate_analysis.py gate_counterfactual.py efficiency.py export_md.py
data/      raw/ (your downloads)  cache/ (cached user sample)  proc_<profile>/ (processed data)
checkpoints/<profile>/<run>/  best.pt last.pt            results/<profile>/  everything produced by runs and reports
docs/      PROJECT.md (rules, design notes)  PROGRESS.md  HARDWARE.md  OPTIONS.md  TUTORIAL.md        thesis/  chapters + RESULTS_MAP.md
AGENTS.md  rules for any AI assistant working on the repo
```

---

## 4. Configuration: one file, organised like the project

**Everything is in `configs/config.yaml`.** The file is ordered the way the project runs, every block names the thesis chapter it belongs to, the command that reads it, and from which step you must re-run the pipeline if you change it. Open it side by side with this section.

### 4.1 The three parts of the file
| Part | What it holds | How you use it |
|---|---|---|
| **A: base settings** | stages 0-10 in pipeline order (below) | edit defaults here |
| **B: profiles** | presets for a machine / data size: `quick`, `cpu`, `gtx950`, `colab`, `full` | `--profile NAME` or `export AFHE_PROFILE=NAME` |
| **C: variants** | named experiments = rows of the ablation matrix | `--variant NAME` |

**Precedence (later wins):** Part A < profile < variant < `--set section.option=value`.
```bash
python -m src.config                                         # resolved config, grouped by stage
python -m src.config --list                                  # all stages, profiles and variants
python -m src.config --profile gtx950 --variant afhe_text_rich
python -m src.train.run --variant mamba --set train.lr=0.0005 model.emb_dim=32
python -m src.data.embed --set "plm.text_fields=[title,description]"       # quote lists in Git Bash
```
A misspelt option (`train.lrr`), an unknown profile/variant, or an invalid value (e.g. `model.use=[]`) stops immediately with a message. Use the **same profile for every step** of one experiment line: each profile has its own folders (`data/proc_<profile>`, `results/<profile>`, `checkpoints/<profile>`).

### 4.2 Part A, stage by stage
| Stage | Block | Thesis | Read by | What it controls | Re-run from |
|---|---|---|---|---|---|
| 0 | `seed` | repro. | all | base seed: which items are cold, user shuffling | split |
| 1 | `paths` | - | all | raw / proc / ckpt / results folders | - |
| 2 | `hw` | - | embed, train, eval | device, threads, GPU memory cap, fp16 AMP, gradient accumulation, activation checkpointing, eval batch | nothing |
| 3a | `data` acquisition | 4.1 | preprocess | category, k-core, `user_sample_pct`, `max_users`, `max_lines` | preprocess |
| 3b | `data` protocol | 4.2 | split, loaders | `max_seq_len`, `cold_item_frac` | split |
| 4 | `segments` | 4.2 | split, metrics | thresholds of few / tail / mid / head | split |
| 5 | `plm` | 3.2 (L) | embed | sentence-transformer name, item text fields, per-field caps, labels, prefix, token limit | embed |
| 6 | `model` | 3.2-3.5 | train, eval | 6a sizes, 6b Mamba, 6c SASRec, 6d LightGCN + `collab_dropout`, 6e `sem_in_seq`, 6f gate, 6g `use` / `fusion` / `pair_term` | train |
| 7 | `train` | 3.6 / 4.5 | train.run | epochs, batch, lr, negatives, early stopping | train |
| 8 | `eval` | 4.3 | train.run, full_rank | `k`, sampled negatives, **seeds**, full-ranking subset size / batch / user seed | evaluate |
| 9 | `experiments` | 4.4 | sweep, efficiency | default variant lists of the sweep and of the efficiency benchmark | - |
| 10 | `report` | 4.6 / 5 | report, final_report | comparison pairs, non-inferiority margin, bootstrap size | report |

Re-run order: `preprocess -> split -> embed -> train -> evaluate -> report` (changing an early stage invalidates everything after it). The YAML comments explain each individual option, its allowed values and its effect.

### 4.3 Part B: profiles
| Profile | Use | Data | Training | Notes |
|---|---|---|---|---|
| `quick` | pipeline check on any machine | 1% users, <=2000 | 3 epochs | results meaningless |
| `cpu` | your PC without GPU | 2%, <=3000 users, seq 30 | batch 128, 50 negatives, 15 epochs | |
| `gtx950` | GTX 950 (~1.5 GB) | 5%, <=10000 users, seq 30 | batch 32 x accum 4, grad checkpointing, no AMP | needs a CUDA PyTorch that supports sm_52 |
| `colab` | free T4 | 8%, <=20000 users, seq 50 | batch 256, fp16 AMP, 20 epochs | outputs on Google Drive |
| `full` | modifier | all users | 30 epochs | combine: `--profile colab+full` |

### 4.4 Part C: variants (ablation matrix rows)
Each is `{model: <family>, set: {section.option: value}}`:
- **C1 baselines:** `sasrec`, `mamba`, `lightgcn`
- **C2 evidence streams:** `afhe_LM_fixed`, `afhe_LM_adaptive`, `afhe_LMG_equal`, `afhe_LMG_fixed`, `afhe_LMG_adaptive` (the proposed model)
- **C3 design checks:** `afhe_literal` (no pair term), `afhe_noavail` (gate without availability features), `afhe_semseq`
- **C4 collaborative-dropout curve:** `afhe_cdrop0`, `afhe_cdrop5`, `afhe_cdrop7`
- **C5 item text:** `afhe_text_title`, `afhe_text_rich`, `afhe_text_all`
- **C6 sentence-transformer:** `afhe_plm_mpnet`, `afhe_plm_bge`

**Add your own:** one line in Part C, e.g. `afhe_d128: {model: afhe, set: {model.d_f: 128, model.emb_dim: 128}}`, then `python -m src.train.run --variant afhe_d128 --seed 1`. To include it in the default sweep, add its name to `experiments.sweep_variants`.

### 4.5 Common configuration tasks
| I want to ... | Change | Then re-run from |
|---|---|---|
| more data / more users | `data.user_sample_pct`, `data.max_users` (profile or `--set`) | preprocess |
| fewer GPU out-of-memory errors | `train.batch_size` down + `hw.accum_steps` up, `hw.grad_ckpt=true`, `data.max_seq_len` down | train |
| other sentence-transformer | `plm.name` (+ `plm.max_seq_length`) | embed |
| other item text | `plm.text_fields`, `plm.max_chars`, `plm.labels` | embed |
| larger / smaller segments | `segments.*`, `data.cold_item_frac` | split |
| more cold items visibility | `model.collab_dropout` up | train |
| metrics at another cut-off | `eval.k` | evaluate all models |
| different comparisons in REPORT.md | `report.pairs`, `report.margin` | report |
| a new experiment row | add a variant in Part C | train that variant |

## 5. Data pipeline

Set the profile first: `export AFHE_PROFILE=cpu`.

### 5.1 preprocess
```bash
python -m src.data.preprocess --debug      # tiny check: 200k review lines
python -m src.data.preprocess              # real run
```
What it does: reads the review file (progress bar with ETA) keeping only users selected by a hash of the user id (`user_sample_pct`), applies the **5-core filter** (every user and item has >=5 interactions), shrinks to `max_users` by searching the number of raw users (the k-core is re-applied on every try so the data stays valid), remaps ids (0 = padding), reads item metadata, and writes `data/proc_<profile>/`: `interactions.csv` (u,i,ts), `items.csv` (i,asin,text), `items_meta.jsonl` (all raw text fields). The sampled raw rows are cached in `data/cache/` so re-running with another `max_users` skips the slow file read (`--no_cache` forces a re-read).

*Sample log (real format):*
```
[0:04:16]   rows: 868,698 | users: 366,472 | items: 258,713
[0:04:19]   after k-core: users 7,433 | items 4,836 | interactions 56,969
[0:04:20]   try 4,350 raw users -> 3,001 users, 1,312 items after k-core
[0:05:36]   field coverage: title 100%, categories 98%, store 91%, main_category 99%, features 80%, description 74%, details 100%
DONE users=2998 items=1310 inter=21673 avg_seq=7.2 no_meta=0
```
**What to check:** users near `max_users`; items at least ~1000 (else the cold/few segments become tiny); `avg_seq` (>=5 by construction); field coverage (decides which `plm.text_fields` are worth using). If users < `max_users`, raise `data.user_sample_pct`; if the final step says "no data left", same fix.

### 5.2 split
```bash
python -m src.data.split
```
Per user (time ordered): last item = **test**, second last = **validation**, the rest = **training**. A random `cold_item_frac` of items is removed from *all* training data and histories (true cold start): they only appear as targets/negatives. Item **segments** are assigned from training counts. Output `split.pkl` and a table:
```
users=6204 items=4150 train=6203 val=5890 test=6204 cold_items=207
head  items=      8 test_targets=    168
mid   items=    238 test_targets=   1090
tail  items=   1782 test_targets=   2255
few   items=   1881 test_targets=   2284
cold  items=    241 test_targets=    407      <- (earlier debug data)
```
**What to check:** each segment's `test_targets` (aim for a few hundred or more, especially few and cold) and that head is not empty. Adjust `segments.*` thresholds or `cold_item_frac` (then re-run split) if a segment is too small.

### 5.3 embed
```bash
python -m src.data.embed
```
Builds each item's text from `plm.text_fields`, encodes it with the frozen sentence-transformer, and writes `sem_<model>_<fields>_<hash>.npy` (row 0 = padding) plus a `.json` sidecar (token statistics, % truncated, example texts). The log shows e.g. `mean_tokens=21, truncated 0.0%` and an example text, so you can verify what the model sees.

### 5.4 Choosing item text and the encoder (and registering it as an ablation)
```bash
python -m src.data.embed --set "plm.text_fields=[title,categories,store,features,description]" plm.max_seq_length=256
python -m src.data.embed --set plm.name=BAAI/bge-small-en-v1.5
python -m src.data.embed --variants afhe_text_rich afhe_plm_mpnet        # use the settings of ablation variants
```
Fields: `title, categories, store, main_category, features, description, details` (order matters; text is joined with ` | `). `plm.max_chars` caps each field (default 300; features/description 600). `plm.labels: true` writes `field: value`. `plm.prefix` supports models needing one (e.g. `"passage: "`). Several embeddings coexist because the file name encodes the settings. `sweep` creates missing embeddings for `afhe*` variants automatically. Rating counts and "bought together" lists are deliberately **not** offered (they leak held-out information).

### 5.5 Sanity checks before training
```bash
python -m src.data.loaders      # shapes of the first train/val/test batch
python -m src.eval.metrics      # popularity baseline: every trained model should beat it overall
```
(these two read the profile from `AFHE_PROFILE`).

---

## 6. Models and variants

| Model (`--model`) | Evidence | Notes |
|---|---|---|
| `sasrec` | ID sequence | Transformer baseline |
| `mamba` | ID sequence | selective state-space baseline (pure PyTorch) |
| `lightgcn` | graph | collaborative baseline; cold items score 0 |
| `afhe` | L+M+G with gate | the proposed model; defaults = `afhe_LMG_adaptive` |
| `popularity`, `content`, `random` | none/semantic | no training; run via `eval.full_rank --baseline` |

Switches of `afhe` (all under `model.*`): `use` (subset of L,M,G), `fusion` (`adaptive` learned per-candidate gate, `fixed` learned global weights, `equal` 1/3 each), `pair_term` (add z_M*z_L to the scorer input; **deviation from the proposal**, ablated by `afhe_literal`), `gate_feats` (give the gate the availability features), `sem_in_seq`, `collab_dropout` (fraction of items treated as cold per training step so the gate learns to ignore missing graph evidence). Design notes and deviations are in `docs/PROJECT.md`.

Training objective: for every history prefix, one positive and `n_neg` negatives; cross-entropy over the candidate list. Negatives are **stratified** (a segment is chosen uniformly, then an item inside it) so tail items receive gradient.

---

## 7. Training

### 7.1 One run
```bash
python -m src.train.run --variant mamba --seed 1 --debug        # 2 epochs x 20 batches: does it run?
python -m src.train.run --variant mamba --seed 1                # real run
python -m src.train.run --variant afhe_LMG_adaptive --seed 1 --set train.epochs=30
python -m src.train.run --model afhe --tag _try1 --seed 1       # --tag gives a separate run name
```
Flags: `--variant` (Part C of config.yaml) or `--model`; `--seed`; `--tag`; `--debug`; `--profile`; `--set ...`.
*Sample log (format; numbers illustrative):*
```
[0:00:03] device=cpu threads=6
[0:00:03] profile=cpu batch=128x1 amp=False grad_ckpt=False max_users=3000 seq=30 epochs=15
[0:00:09] model afhe_LMG_adaptive: 612,481 parameters
[0:00:09] manifest: commit=a1b2c3d config_hash=9f3e1a2b torch=2.x cuda=None gpu=None threads=6
[0:07:12] ep 1 loss 4.4620 t 421s | val ndcg 0.0912 hr 0.1890
[0:14:20] ep 2 loss 4.2105 t 418s | val ndcg 0.1103 hr 0.2290
...
[1:20:05] early stop (best epoch 9, val ndcg 0.1281)
[1:21:30] TEST: all: N0.1250 H0.2410 (n=3000) | head: ... | few: ... | cold: ... | ARP 21.3 Cov 0.412
[1:21:31] DONE afhe_LMG_adaptive_s1 | total 81.2 min | best epoch 9 | results saved
```
A progress bar shows batches and live loss within each epoch.

### 7.2 What a run writes
- `checkpoints/<profile>/<run>/best.pt` (best validation epoch), `last.pt` (resume state, every epoch) and **`model.pt`** (best weights + the resolved config + metrics in one self-describing file, written when the run ends). The run log prints the absolute path of every saved file (`checkpoint folder: ...`, `saved best model ...`, `MODEL SAVED: ...`). Folder = `paths.ckpt` of your profile (`checkpoints/cpu`, `checkpoints/gtx950`, ...; no profile: `checkpoints/`); debug runs end with `-debug`.
- **Find / check / load saved models:**
```bash
python -m src.eval.list_runs [--profile cpu] [--find]     # every run, its files, sizes, dates; --find lists all .pt files anywhere in the project
python -m src.models.checkpoint mamba_s1 --profile cpu    # verify a saved model loads, show family/variant/seed/best epoch/test NDCG
```
```python
from src.models.checkpoint import load_trained
model, cfg, sp, info = load_trained("mamba_s1", profile="cpu")      # model.score({"u": ..., "hist": ..., "cand": ...}) -> scores
```
- `results/<profile>/<run>.json`: test and validation metrics (overall + per segment), per-epoch history, seconds/epoch, full manifest. `<run>_test.npz`: per-user ranks for statistical tests.
- `results/<profile>/logs/<run>.log` (every line timestamped) and `manifests/<run>.json`.

### 7.3 Interruptions and re-runs
Re-running the **same command resumes** from `last.pt`. A finished run re-evaluates from `best.pt`. **If you change config options and reuse the same run name, delete `checkpoints/<profile>/<run>/` or use `--tag`**, otherwise it resumes from an incompatible checkpoint. Debug runs are named `<run>-debug` and never mix with real ones.

### 7.4 Hardware options (all in `hw.*`)
`device` (auto/cpu/cuda; falls back to CPU with a warning), `threads`, `gpu_mem_fraction`, `amp` (fp16 on CUDA; Mamba scan and graph multiply stay fp32), `accum_steps` (effective batch = `train.batch_size` x accum), `grad_ckpt` (recompute Mamba activations: less memory, slower), `eval_batch_size`. Out of GPU memory? lower `train.batch_size` and raise `accum_steps` to compensate; lower `data.max_seq_len`; enable `grad_ckpt`. Epoch logs print peak GPU memory so you can tune.

---

## 8. Running the experiments

### 8.1 Sweep (many runs, resumable)
```bash
python -m src.train.sweep --seeds 1                          # default 7 variants, seed 1 first
python -m src.train.sweep --variants mamba afhe_LMG_adaptive --seeds 1 2 3
python -m src.train.sweep --variants afhe_text_rich afhe_plm_mpnet --seeds 1     # embeddings created automatically
python -m src.train.sweep --profile colab --seeds 1 2 3
```
Finished runs are skipped (`skip ... already done`), interrupted ones resume, so after a crash or Colab disconnect just rerun the same command. Log: `results/<profile>/logs/sweep.log`.

### 8.2 Recommended order (cheap to expensive)
1. `--debug` run of one variant (pipeline OK) -> check `python -m src.eval.metrics`.
2. Baselines without training: `python -m src.eval.full_rank --baseline popularity --mode sampled` (also `content`, `random`).
3. One seed of the 4 core variants: `mamba`, `afhe_LM_fixed`, `afhe_LMG_fixed`, `afhe_LMG_adaptive`. Look at the learning curves; tune `collab_dropout`, `lr`, `n_neg` if the loss falls but validation NDCG does not.
4. 3 seeds for the core variants + `sasrec`, `lightgcn`.
5. Ablations with 1 seed: `afhe_literal, afhe_noavail, afhe_LMG_equal, afhe_cdrop0, afhe_cdrop5, afhe_cdrop7`, then text/encoder variants if time allows.
6. Full ranking, gate analyses, efficiency, reports (sections 9-11).

---

## 9. Evaluation

### 9.1 Sampled protocol (default, in every run)
For each test user the true next item competes with `eval.n_neg_eval` (=100) sampled negatives, **identical for all models of the same seed**. Reported for all targets and **per segment of the target item**:
- **NDCG@10, HR@10 (= Recall@10 with one target), MRR@10**
- **Visibility:** `ARP@10` (average popularity of recommended items, lower = less popularity concentration), `Coverage@10` (share of catalog recommended), `Gini@10` (exposure inequality), `rec_share/<segment>` (share of top-10 slots per segment), and `tail_share` (tail+few+cold).
Caveat: sampled metrics favour popular items; therefore also run the full-ranking check.

### 9.2 Full-catalog ranking
```bash
python -m src.eval.full_rank --variant afhe_LMG_adaptive --seed 1 --n_test 2000 --bs 16
python -m src.eval.full_rank --baseline content --mode full
```
Every item is a candidate (history excluded) for a fixed subset of `--n_test` users (same users for all models). Needs the trained `best.pt` for `--variant`. Results go to `<run>_full.json`; reports use `--full` to read them. Expensive on CPU: use `--n_test 500`.

### 9.3 Baselines without training
`popularity` (training count + tiny noise for tie-breaking), `content` (cosine between mean PLM embedding of the history and the candidate; works for cold items), `random`. Use `--tag` if you run `content` with different text/encoder settings so results do not overwrite each other.

---

## 10. Analysis tools

```bash
python -m src.eval.gate_analysis --variant afhe_LMG_adaptive --seed 1       # mean g_L,g_M,g_G + entropy per candidate segment (CSV + stacked-bar PNG)
python -m src.eval.gate_counterfactual --variant afhe_LMG_adaptive --seed 1 # hide ALL graph evidence; does g_G drop and g_L/g_M rise?
python -m src.eval.efficiency                                               # params, ms/candidate, ms/user (batch 1), peak GPU MB, train sec/epoch
```
*Sample `gate_*.csv` (illustrative) , the pattern H4 predicts:*
```
segment  n_cand   g_L     g_M     g_G
head     ...      0.28    0.31    0.41
mid      ...      0.31    0.33    0.36
tail     ...      0.38    0.34    0.28
few      ...      0.46    0.35    0.19
cold     ...      0.57    0.40    0.03
```
`gatecf_*.csv` has rows `normal` and `graph_hidden`; if the gate really uses availability, `g_G` collapses in `graph_hidden` and NDCG drops only moderately.

---

## 11. Results and reports

### 11.1 One command for everything
```bash
python -m src.eval.final_report          # runs all aggregations, writes results/<profile>/REPORT.md
```
`REPORT.md` sections: 1 run inventory (variants, seeds, parameters, git commit, device, config hash) · 2 data statistics per segment and the item-text/encoder settings · 3 main sampled results (mean ± std over seeds; accuracy table and visibility/cost table) · 4 full-ranking results (if present) · 5 **ablation matrix** · 6 NDCG with 95% bootstrap CIs · 7 pairwise comparisons from `report.pairs` · 8 gate analysis · 9 trade-off plot and learning curves · 10 efficiency · 11 reproducibility (commit, versions, resolved config).

### 11.2 The individual report commands
```bash
python -m src.eval.report                         # summary.csv/_std.csv/.tex  (mean ± std over seeds)
python -m src.eval.report --ci                    # bootstrap CIs per variant and segment  -> ci.csv
python -m src.eval.report --compare mamba afhe_LMG_adaptive         # per seed, per segment: Mann-Whitney U + paired Wilcoxon, relative gain
python -m src.eval.report --ci-diff mamba afhe_LMG_adaptive --margin 0.005   # paired bootstrap B-A; non-inferiority (H5)
python -m src.eval.report --tradeoff              # accuracy vs tail exposure (PNG+CSV)
python -m src.eval.report --matrix                # ablation matrix
python -m src.eval.report --curves                # validation NDCG per epoch
python -m src.eval.report --full ...              # same, using full-ranking results
```

### 11.3 The ablation matrix (sample, illustrative)
Only options that **differ** between variants appear, so the table shows exactly what each row changed:
```
variant            seeds  _model  model.use  model.fusion  plm.name         plm.text_fields        ndcg@10/all  ndcg@10/few  ndcg@10/cold  gini@10
mamba              3      mamba   -          -             -                -                      0.xxxx       0.xxxx       0.xxxx        0.xxxx
afhe_LM_fixed      3      afhe    [L,M]      fixed         all-MiniLM-L6-v2 [title,categories,..]  ...
afhe_LMG_adaptive  3      afhe    [L,M,G]    adaptive      all-MiniLM-L6-v2 [title,categories,..]  ...
afhe_text_rich     1      afhe    [L,M,G]    adaptive      all-MiniLM-L6-v2 [title,...,description] ...
```
### 11.4 Reading results: hypothesis decision rules
| Hypothesis | Where to look | Supported if |
|---|---|---|
| H1 semantic helps Mamba | `--ci-diff mamba afhe_LM_fixed` | CI of the difference above 0, esp. in few/cold rows |
| H2 / RQ3 adaptive beats fixed | `--ci-diff afhe_LMG_fixed afhe_LMG_adaptive`, `--compare` | difference above 0 (also vs `afhe_LMG_equal`); consistent across seeds |
| H3 larger gain on sparse segments | `compare_*.csv` column `rel_gain_%` per segment | few/cold gain > head gain |
| H4 / H6 gate shifts to semantic | `gate_*.csv`, `gatecf_*.csv` | g_L increases, g_G decreases head -> cold; g_G drops when graph hidden |
| H5 no overall loss | `cidiff_...csv`, row `all` | `noninferior=True` (CI lower bound > -margin) in every seed/evaluation |
| trade-off | `tradeoff.png`, `afhe_cdrop*` | accuracy/visibility curve; no collapse of overall NDCG |
| robustness | `summary_full.csv` | model ranking agrees with the sampled results |
Interpretation guidance: state per-segment sample sizes (`n`), report CIs not only means, and never write a number into the thesis that is not in a generated table.

### 11.5 Where files are
```
results/<profile>/  <run>.json  <run>_test.npz  <run>_full.json  <run>_fullrank.npz  logs/  manifests/
                    summary*.csv|tex  ci*.csv  compare_*.csv  cidiff_*.csv  ablation_matrix*.csv  tradeoff*.csv|png  curves.png
                    gate_*.csv|png  gatecf_*.csv  efficiency.csv  REPORT.md
```

---

## 12. Colab workflow (for heavy runs)
1. **Locally:** `export AFHE_PROFILE=colab`, run `preprocess`, `split`, `embed` (outputs go to `./drive_afhe/proc`, the local stand-in for your Drive folder).
2. **Copy** the folder `drive_afhe` to Google Drive as `MyDrive/afhe`.
3. **In Colab** (GPU runtime):
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone -b feature/afhe-rec-implementation https://github.com/amndlvr98/master-thesis.git   # private repo: use a token URL
%cd master-thesis
!pip install -r requirements.txt
!python -m src.train.sweep --profile colab --seeds 1
```
4. Checkpoints and results are written to `MyDrive/afhe/ckpt` and `/results`, so a disconnect loses nothing; rerun the same sweep command to resume. Run `eval.full_rank`, `gate_analysis`, `efficiency` the same way with `--profile colab`.
5. Copy `MyDrive/afhe/results` back to local `drive_afhe/results` and run `python -m src.eval.final_report --profile colab` locally.

---

## 13. Working on the code
- **Rules** (`AGENTS.md`): deliver changes as numbered patches; minimum code; all hyperparameters in config; every run saves a manifest; no results claimed without a run; tick `docs/PROGRESS.md`.
- **Add a variant:** one line in Part C of `configs/config.yaml` (section 4.4).
- **Add a config option:** put the default (with a comment: meaning, values, re-run note) in the right stage of `configs/config.yaml`, read it in code, add a check in `config.validate` (`src/config.py`). It then appears in the manifest and, when it differs between variants, in the ablation matrix automatically. Document it in `docs/OPTIONS.md`.
- **Add a model:** write `src/models/<name>.py` with a class exposing `score(batch)` (batch has `u`, `hist`, `cand`; return `[B, C]` scores), register it in `src/models/__init__.py` (`build`), add variants for it.
- **Git hygiene:** commit your own changes on the feature branch; `data/`, `checkpoints/`, `drive_afhe/`, `patches/` are git-ignored; result JSON/CSV/PNG may be committed.

## 14. Thesis writing
```bash
python -m src.eval.final_report
python -m src.eval.export_md --build      # CSV/PNG -> thesis/generated, thesis/figures; assembles thesis/thesis_full.md
pandoc thesis/thesis_full.md -o thesis.docx --toc --number-sections
```
Chapters live in `thesis/0*.md` with `{{...}}` slots and `<!-- include: generated/x.md -->` markers; `thesis/RESULTS_MAP.md` maps each research question to its experiment, command, output file and thesis section. Verify every reference in `thesis/08_references.md`.

---

## 15. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `hw.device=cuda but CUDA is unavailable` | CPU-only PyTorch build; install a CUDA build or use the `cpu` profile (section 2.1) |
| `no data left after filtering` / users 0 | `user_sample_pct` too small for the 5-core filter; raise it (re-reads once, then cached) |
| users < `max_users` warning | raise `data.user_sample_pct` |
| a segment has very few test targets | change `segments.*` or `cold_item_frac`, re-run `split`; report limitation |
| `sem_...npy not found` | create it: `python -m src.data.embed [--variants V] [--set ...]` (sweep does it for `afhe*`) |
| CUDA out of memory | lower `train.batch_size`, raise `hw.accum_steps`, lower `data.max_seq_len`, `hw.grad_ckpt=true` |
| no model file found | `python -m src.eval.list_runs --find` (folders depend on the profile; debug runs end with `-debug`); the run log prints the saved paths |
| run resumes from a wrong state | stale checkpoints (data changed) are detected and training restarts with a warning; or delete the run folder / use `--tag` |
| summary shows old/debug runs | debug runs carry `-debug` and are ignored; delete stale JSONs from older versions |
| `--compare` / `--ci-diff` empty | both variants need runs with the same seeds (and `npz` files); for `--full` run `full_rank` for both with the same `--n_test` |
| training loss falls, validation does not | graph branch memorising: raise `model.collab_dropout`, lower `lr`, check `n_neg` |
| `git am` fails | `git am --abort`, apply patches in order; stale session: `rm -rf .git/rebase-apply` |
| Windows console encoding errors | logs are ASCII; if you see them, run `export PYTHONIOENCODING=utf-8` |

## 16. Suggested 8-week schedule
| Weeks | Do |
|---|---|
| 1 | setup, raw data, `preprocess`/`split`/`embed` on `cpu`, sanity checks, popularity baseline |
| 2 | decide final data size per profile; train `sasrec`, `mamba`, `lightgcn` (1 seed); fix issues |
| 3-4 | `afhe` variants (1 seed), tune `collab_dropout`/`lr`; prepare Colab data |
| 5 | 3 seeds of core variants on Colab; baselines; full ranking |
| 6 | ablations, text/encoder variants, gate analyses, efficiency, `final_report` |
| 7-8 | thesis chapters from generated tables; buffer; verify references |

## 17. Cheat sheet
```bash
export AFHE_PROFILE=cpu                                  # or gtx950 / colab / quick
python -m src.config --variant afhe_LMG_adaptive         # show resolved config
python -m src.data.preprocess && python -m src.data.split && python -m src.data.embed
python -m src.train.run --variant mamba --seed 1 [--debug]
python -m src.eval.list_runs --find                      # where are my saved models?
python -m src.train.sweep --seeds 1 2 3
python -m src.eval.full_rank --baseline popularity --mode sampled
python -m src.eval.full_rank --variant afhe_LMG_adaptive --n_test 2000
python -m src.eval.gate_analysis ; python -m src.eval.gate_counterfactual ; python -m src.eval.efficiency
python -m src.eval.final_report                          # -> results/<profile>/REPORT.md
python -m src.eval.export_md --build                     # -> thesis/thesis_full.md
```

## 18. Glossary
**Segment**: item group by training count (head/mid/tail/few/cold). **Cold item**: held out from training. **k-core**: every user/item has >= k interactions. **Leave-one-out**: last item test, second last validation. **Sampled / full ranking**: target vs 100 sampled negatives / vs the whole catalog. **NDCG, HR, MRR**: ranking quality of the true item in the top 10. **ARP / coverage / Gini**: popularity concentration and exposure of the recommendation lists. **Gate**: network giving per-candidate weights to evidence streams. **Collaborative dropout**: treat random items as cold during training. **Non-inferiority**: the CI lower bound of the accuracy change is above -margin. **Manifest**: saved record of config, code version, environment and data statistics of a run. **Profile / variant**: hardware preset / named experiment configuration.
