# Question / hypothesis -> variants -> where it is answered in the report (thesis version 3)
| Question | Variants | Report section |
|---|---|---|
| P1 / P2: higher Sparse Recall@50 / Cold Recall@20 (cold-only pool) than the strongest baseline at gamma* | `afhe` vs strongest of the baselines and their +P/+C/+B views (validation) | Summary (forest), Evidence |
| P3 / H8: overall and warm-macro NDCG@10 not worse (margin delta) | `afhe` vs strongest baseline | Summary, Evidence |
| P4 / H7: learned gate routes better than the count rule | `afhe` vs `g3_rule_gate` (routing regret from single-expert ranks) | Evidence |
| H1: text input helps on Sparse items (SASRec and GRU) | `sasrec_text` vs `sasrec`, `gru4rec_text` vs `gru4rec` | Summary (hypotheses) |
| H2: the leak-free graph expert does not hurt | `afhe` vs `e3_no_graph`; `e5_standard_graph` shows the leak | Summary, Ablations |
| H3: masked gate beats unmasked gate on Cold items (both pools) | `afhe` vs `g1_unmasked` | Summary |
| H4 / H15: cross-fitting helps the learned gate more than a fixed gate | `afhe`, `g5_insample_gate`, `g4_fixed_weights`, `g4_fixed_insample` | Summary |
| H5: shrinkage beats ID-only and hard switch on Few and Tail | `afhe` vs `r1_id_only`, `r2_hard_switch` | Summary |
| H6: content gate beats count-rule and count-only gates | `afhe` vs `g3_rule_gate`, `g2_count_gate` | Summary |
| H10: not Pareto-dominated, dominates concatenation fusion | dominance table over `eval`/`stats.dominance` models | Operating point |
| H11 / H12 / H18: debiased recall, unique hits, metric robustness | `afhe` vs strongest baseline | Summary |
| What does each component contribute | `g1`-`g8`, `r1`, `r2`, `e1`-`e5`, `x1`, `f6`, `f13`, `f14` | Ablations |
| Does the prior explain the gain? | `+P`, `+C`, `+B` views of baselines; `e4_no_prior`; gamma-frontier (table `frontier`) | Operating point |
| ACC1-ACC3 / H19 / H20: the accuracy model beats the baselines overall | `afhe_acc` vs strongest acc baseline, vs `sasrec`, `acc_no_graph` | Summary, Evidence |
| Which evidence / design choice helps overall accuracy | `acc_no_text`, `acc_no_graph`, `acc_equal_gate`, `ao8`, `ao14`, `ao19`, `ao20_*` vs `afhe_acc` | Ablations |
| Visibility of sparse items | exposure, sparse precision / hits, CWP, MPR | Results |
| Warm-up curve, history-length strata | count / history bins (table `strata`) | Operating point |
| Cost | parameters, training time (experts + folds + gate), inference time, memory | Efficiency |
| Reproducibility and protocol compliance | config snapshot, checklist | Pipeline, Configuration |
