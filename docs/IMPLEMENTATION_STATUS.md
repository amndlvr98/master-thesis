# Implementation status against thesis version 3

What the code does for every part of `docs/PROPOSAL.md`, what it does differently, and what is missing. Update it when a row changes.
Legend: **done** = implemented as written; **simplified** = implemented in a reduced form that is named as such in the code and the report; **missing** = not implemented.

| Thesis | Topic | Status | Where / note |
| :-- | :-- | :-- | :-- |
| 6.1 | Data sets A, B, R, C | done | `data.source amazon` (A, B via `dataset_b`, R via `dataset_r` for the 2018 / 2014 files), `csv` (C via `dataset_c_hm`). The raw files are yours to download. |
| 6.2 | Preprocessing, k-core, text template | done | `s1_data` |
| 6.3 | Splits S1, S2, S3, refit on training + validation | done | `protocol.split s1 / s2 / s3 / s4`, `train.refit`; S4 = future window of the accuracy track |
| 6.4 | Mass-based segments, minimum sizes | done | `segment_ids`, warning when a segment is too small |
| 6.5 | Full ranking, warm / cold pools | done | `rank_instances(pools=...)` |
| 7.3-7.6 | Whitened text, shrinkage representation, experts, prior | done | `s4_models/experts.py`, `blocks.py` |
| 7.7-7.9 | Gate, calibration, reliability, out-of-fold training, inner K-fold, prior weights | done | `s4_models/fusion.py`, `s5_fuse.py`. The gate feature psi_u follows the thesis (sequence state); `fuse.user_summary: text` is a sensitivity variant. |
| 7.10 | Operating point gamma* on validation | done | `s6_eval.operate`; table `operating`, `frontier` (the frontier is shown as means, without intervals) |
| 7.11 | Inference | done | `Fused` |
| 7.12 | Baselines | partly | done: popularity, kNN, prior, GRU4Rec, SASRec (+text), LightGCN, content-only, concatenation family, +P/+C/+B views. **simplified**: ALDI/Heater (`coldgen`), CITIES (`tailctx`), UniSRec (`unisrec_style_*`). **missing**: recency-weighted popularity (needs timestamps in the protocol), BERT4Rec, VQ-Rec, Recformer, TIGER, MELT, CLCRec, DropoutNet, LLM-ESR, LLM text embeddings (X2) |
| 7.13 | Fusion family | partly | done: F0-F7, F9, F12-F15 (see the variant comments). missing: F8, F10, F11 (extended); parameter budgets are checked, not matched automatically |
| 7.14 | Metrics | done | incl. CWP, MPR, log-likelihood (temperature fitted on validation), mean log-rank, sparse precision / hits, chance levels |
| 7.15 | Statistics | done | two-level item-clustered bootstrap, Holm, intersection-union, BH, guardrails, seed-noise check |
| 7.16 | Ablation program | partly | done: G1-G8, G11 (sensitivity), R1-R5, E1-E7, X1, X3, Pr1, Pr2, L1. missing: G9 as a model (the oracle router is a reference in the routing regret), G10 (needs item categories), X2 |
| 7.17 | Training length, loss variants | done | `train.epochs`, `train.loss`, AO17, AO18 |
| 7.18 | Behaviour analyses | partly | done: warm-up curves, crossover n*, history strata (training quantiles), routing agreement AUC, knock-out faithfulness, text degradation, shrinkage kappa / lambda, error taxonomy, case-study data is in the database. missing: stability of the gate under perturbation, bought-together labels |
| 7.19 | Dominance, unique hits, oracle union, debiased metrics, Shapley lattice | done | `s8_stats/descriptive.py`, `hypotheses.py`; soft hits and judged relevance (H13) missing |
| 7.20 | Analytical properties | tested | `tests/test_core.py` (masking, leak-free graph, folds) |
| 7.21 | Cross-data-set synthesis | done | `python -m afhe synthesis`; equivalence testing across data sets missing |
| 8 | Accuracy track | partly | done: S0 / S4 protocols, AO0-AO29 except AO23, tournament (win matrix, Copeland, Bradley-Terry, top tier), accuracy-cost frontier, degeneracy check, future-window metrics. missing: ensembles EN1-EN5 (H21), AO23 / AR2 (max history length needs a protocol per value), Friedman / Nemenyi across data sets |
| 9.1 | Leakage controls | done | `verify`, tests |
| 9.2 | Diagnostic phase D0-D8 | done | `python -m afhe diagnose`; D0 needs the published numbers in `diagnostics.published` |
| 9.8 | Confirmatory discipline | done | `freeze`, `deviation`, tiers, checklist |
| App. B | Search spaces | partly | `tune.space` holds the main ranges; compare with Appendix B before the confirmatory run |
| App. C | Checklist | done | report, Pipeline section |

## Known deviations from the text of the thesis
1. The selection metric defaults to validation NDCG@20 (`train.select_k`); the accuracy profile uses NDCG@10.
2. Hypotheses that need more than one data set (H9, H19 on two data sets, H22 across data sets) are evaluated per database; `synthesis` combines them.
3. The data-scale study (H14, AO27) trains on a random share of the users' sequences and evaluates on all test users; the graph expert has no ID embedding for the removed users.
4. The text encoder is fixed per database; comparing encoders (X2, AO26 encoder size) needs a separate profile and database.
5. Models are compared on the same users; the baselines' +P views use the prior of the `prior` run, not a prior refit per baseline.
