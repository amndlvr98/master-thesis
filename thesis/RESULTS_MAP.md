# Research question / hypothesis -> experiment -> output
| RQ / H | Variants (configs/config.yaml, Part C) | Command(s) | Output file(s) | Thesis section |
|---|---|---|---|---|
| RQ1 / H1 semantic helps Mamba | mamba vs afhe_LM_fixed | sweep; `report --compare mamba afhe_LM_fixed` | summary.csv, compare_*.csv | 5.4 |
| RQ2 graph adds gains | afhe_LM_fixed vs afhe_LMG_fixed; lightgcn | `report --compare afhe_LM_fixed afhe_LMG_fixed` | compare_*.csv | 5.4 |
| RQ3 / H2 adaptive > fixed | afhe_LMG_fixed, afhe_LMG_equal, afhe_LMG_adaptive | `report --compare afhe_LMG_fixed afhe_LMG_adaptive`; `--ci-diff` | compare_*.csv, cidiff_*.csv | 5.4 |
| RQ4 / H3 larger gain on sparse segments | same pairs, per segment | `report --ci`, `--compare` (segment rows) | ci.csv, compare_*.csv | 5.3 |
| RQ5 / H4 / H6 gate shifts to semantic | afhe_LMG_adaptive | `eval.gate_analysis`; `eval.gate_counterfactual` | gate_*.csv/png, gatecf_*.csv | 5.5 |
| RQ6 / H5 no overall accuracy loss | mamba/sasrec vs afhe_LMG_adaptive | `report --ci-diff mamba afhe_LMG_adaptive --margin 0.005` | cidiff_*.csv | 5.6 |
| visibility vs accuracy | afhe_cdrop0/default/cdrop5/cdrop7 | `report --tradeoff` | tradeoff.csv/png | 5.6 |
| design checks | afhe_literal, afhe_noavail, afhe_semseq | sweep; `report --compare` | summary.csv | 5.4 |
| cost | all | `eval.efficiency` | efficiency.csv | 5.7 |
| RQ7 / H7 transfer (optional) | afhe_LMG_adaptive on Books | patch 0020 | summary | 5.8 |
| baselines | popularity, content, random | `eval.full_rank --baseline X --mode sampled` | summary.csv | 5.1 |
| full-ranking check | all trained + baselines | `eval.full_rank --variant V` ; `report --full` | summary_full.csv | 5.2 |
| text / encoder choice | afhe_text_title, afhe_text_rich, afhe_text_all, afhe_plm_mpnet, afhe_plm_bge | `sweep --variants ...` (creates embeddings), `report --matrix` | ablation_matrix.csv, summary.csv | 5.4 |
