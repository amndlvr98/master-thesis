# Experimental Setup

## 4.1 Data
Amazon Reviews (Electronics) {{version, e.g. 2023}} with 5-core filtering. Because of compute limits, users are sampled by a hash of the user id ({{user_sample_pct}} %) and capped at {{max_users}} users, then 5-core filtered again. Final statistics: {{users}} users, {{items}} items, {{interactions}} interactions, average sequence length {{avg_len}}, sparsity {{x}} %. Item text = title | category path | store (`items.csv`). Maximum sequence length {{50/30}}.

## 4.2 Protocol
Chronological leave-one-out: last item = test, second-last = validation, rest = training. {{5}} % of items are held out **entirely** from training (true cold-start): they are removed from training histories and graph, appear only as targets or negatives. Items are assigned to segments by training count: cold (0), few-shot ($\le$ {{5}}), tail ($\le$ {{20}}), mid ($\le$ {{100}}), head (> {{100}}). Test targets per segment: {{table from split.log}}.

## 4.3 Metrics
NDCG@10, HR@10 (= Recall@10 with one target) overall and per segment of the target [12]; ARP@10, Coverage@10, Gini@10 of exposure and the share of tail/few-shot/cold items in the top-10 [5], [6]. Main protocol: target vs {{100}} sampled negatives (identical per seed for all models). Robustness: full-catalog ranking on {{2000}} fixed test users. Sampled metrics can be biased [TODO cite]; therefore both are reported.

## 4.4 Models
| Name | Description |
|---|---|
| popularity, content, random | non-trained baselines (content = cosine of PLM embeddings of history and candidate) |
| sasrec, mamba | ID-only sequential baselines [2], [4] |
| lightgcn | collaborative baseline [8] |
| afhe_LM_fixed / afhe_LM_adaptive | semantic + sequential, learned global / adaptive weights |
| afhe_LMG_equal / _fixed / _adaptive | all three streams: equal / learned global / adaptive weights |
| afhe_literal, afhe_noavail, afhe_semseq | no pair term / gate without availability features / semantic embedding in history |
| afhe_cdrop0, _cdrop5, _cdrop7 | collaborative dropout 0, 0.5, 0.7 (default 0.3) |
| afhe_text_title / _rich / _all | item-text fields given to the sentence encoder (title only / + features, description / all fields) |
| afhe_plm_mpnet / _bge | other sentence-transformer encoders |

## 4.5 Implementation
PyTorch; frozen {{all-MiniLM-L6-v2}} (384-d); embedding size {{64}}, $d_f$ {{64}}, {{2}} Mamba layers, {{3}} LightGCN layers, Adam lr {{1e-3}}, batch {{256 x accum}}, {{n_neg}} negatives, early stopping on validation NDCG@10 (patience {{3}}), seeds {{1,2,3}}. Hardware profile `{{profile}}` ({{GPU/CPU}}); mixed precision {{yes/no}}. Full configuration: `configs/config.yaml` (stages 0-10, profiles, variants); logs under `results/<profile>/logs/`.

## 4.6 Statistical testing
Mean $\pm$ std over {{3}} seeds. Per-user NDCG@10: Mann-Whitney U and paired Wilcoxon per seed [as in the proposal]; 95 % bootstrap confidence intervals over users; **non-inferiority** for H5: lower bound of the paired CI of the overall NDCG difference > $-${{0.005}} (margin fixed before seeing results). Candidates are seed-specific, so tests are within a seed.
