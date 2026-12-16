# Question / hypothesis -> variants -> where it is answered in the report
| Question | Variants | Report section |
|---|---|---|
| P1 / P2: better on Sparse / Cold items than the best baseline | `afhe` vs best baseline (chosen on validation) | Summary (forest plot), Evidence |
| P3 / H7: overall accuracy not worse (margin delta) | `afhe` vs best baseline | Summary, Evidence |
| P4 / H5: gate moves to semantic evidence as interactions decrease | `afhe` gate statistics | Gate, Evidence |
| H1: semantic input helps SASRec on Sparse items | `sasrec_text` vs `sasrec` | Summary (hypotheses) |
| H2: beats the best single branch and tuned fixed weights | `afhe` vs best of gru4rec, sasrec, sasrec_text, lightgcn, content_only; `a8_fixed_weights` | Summary |
| H3: content gate beats the count rule | `afhe` vs `a9_rule_gate` | Summary |
| H4: larger relative gains on Cold and Few than Head | `afhe` vs best baseline per segment | Summary |
| H6: content-aware gate beats count-only gate | `afhe` vs `a1_count_gate` | Summary |
| What does each component contribute (A1-A13) | `a1_count_gate` ... `a13_df128` | Ablations |
| ACC1-ACC3: the accuracy model beats the baselines overall | `afhe_acc` vs best acc baseline, vs `sasrec` | Summary, Evidence |
| Which evidence helps overall accuracy | `acc_no_text`, `acc_no_graph`, `acc_equal_gate` vs `afhe_acc` | Ablations |
| Visibility of sparse items | exposure of top-K lists (ARP, coverage, Gini, segment shares) | Results |
| Cost | parameters, training time, inference time, memory | Efficiency |
| Reproducibility and protocol compliance | config snapshot, git-independent checklist | Pipeline, Configuration |
