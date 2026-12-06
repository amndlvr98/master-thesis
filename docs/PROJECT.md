# AFHE-Rec — Project Reference (rules, setup, limits, roadmap)

Title: Adaptive Fusion of Heterogeneous Evidence in Sequential Recommendation for Enhancing Low-Interaction and New Item Visibility while Preserving Overall Accuracy.
Repo: github.com/amndlvr98/master-thesis · Branch: `feature/afhe-rec-implementation`

## Core idea
Per (user u, candidate i): semantic z_L(i) (frozen PLM), sequential z_M(u) (Mamba), collaborative z_G(u,i) (LightGCN; zeros for cold items).
Project to shared d_f -> unit-normalize -> gate g=softmax(MLP([zL||zM||zG||c])) -> z_F = gL*zL + gM*zM + gG*zG -> score MLP.
c = [log(1+n_i), log(1+n_u), L_u, I_cold].

## Constraints (free plan, limited HW)
- User is on Claude free plan: minimal tokens, patch-by-patch delivery, no env builds/tests by agent.
- Local: i7-5820K, 32GB RAM, GTX 950 2GB (preprocessing/debug only). Colab free T4 for training (sessions drop: checkpoint to Drive, auto-resume).
- Deadline: 2 months (8 weeks) total.

## Defaults (change only in configs)
PLM all-MiniLM-L6-v2 (384-d) · emb dim 64 · d_f 64 · max seq len 50 · 2 Mamba layers (pure PyTorch) · 100 sampled negatives (stratified) at train, eval vs sampled/full per config · subsample ~50k users option · 3 seeds for final runs only (1 seed in debug).
Data: Amazon Electronics 5-core + metadata; leave-one-out split; cold items held out of training entirely.
Segments by train interactions: head / mid / tail / few / cold (thresholds in config).
Training trick: collaborative dropout (mask graph signal for random items) so the gate learns to route away from zero graph signal.

## Scope
Essential: Mamba backbone, frozen semantic embeddings, LightGCN, projections (PCA-init P_L), candidate-level gate, Electronics experiments, tail/cold eval.
Optional (only if ahead): Amazon Books zero-shot transfer, gate entropy analysis, d_f grid {64,128,256}.
Excluded: LLM fine-tuning, causal debiasing, online A/B.

## Research questions / hypotheses (short)
RQ1/H1 Mamba+semantic > Mamba · RQ2 +LightGCN complementary · RQ3/H2 adaptive > tuned fixed-weight fusion · RQ4/H3 gains larger on sparse segments · RQ5/H4 g_L up, g_G->0 for cold · RQ6/H5 no significant NDCG@10 drop overall · H6 gate varies by tier · H7 transfer (optional).
Metrics: NDCG/Recall/HR@10 (overall + per segment), ARP@K, Coverage@K, train s/epoch, inference ms. Stats: Mann-Whitney U over seeds.
Required ablations: Mamba | Mamba+sem | Mamba+sem+graph fixed weights (tuned) | full adaptive gate.

## Limitations / risks
- Pure-PyTorch Mamba is slower; keep seq len 50.
- Colab disconnects: always resume from checkpoint.
- Gate collapse -> entropy regularizer / temperature.
- Weak cold results -> verify cold items have no graph signal at test and collab dropout is on.
- Fixed-weight baseline must be tuned fairly.

## Patch order
0001 scaffold-repo · 0002 data-download-preprocess · 0003 data-split-segments · 0004 data-loaders-negatives · 0005 semantic-embeddings · 0006 eval-metrics · 0007 model-sasrec-baseline · 0008 model-mamba-encoder · 0009 train-loop · 0010 model-lightgcn-branch · 0011 model-afhe-fusion · 0012 ablation-configs · 0013 run-experiments-stats · 0014 gate-analysis-plots · 0015 hardware-profiles · 0016 progress-logging · 0017 eval-extras · 0018 efficiency-report · 0019 thesis-skeleton · 0020 text-fields-manifest-reporting · 0021 tutorial · 0022 single-config · 0023 checkpoint-visibility · 0024 optional-books-transfer

## 8-week plan
W1-2 data+baselines (0002-0009) · W3-4 AFHE model (0010-0012) · W5-6 experiments/stats/gate/efficiency (0013-0015) · W7-8 writing (0016) + buffer; 0017 only if ahead.

## Design notes (implementation choices / deviations)
- Streams: z_L=P_L(PLM(i)) (PCA-init), z_M=P_M(Mamba(hist)), z_G=P_G(e_u*e_i) (LightGCN; 0 for cold/masked items, P_G has no bias). All unit-normalized then x sqrt(d_f) (constant scale, direction unchanged).
- Gate input: [z_L||z_M||z_G||c], c=[log1p(n_i_eff), log1p(n_u), L_u/L_max, I_cold]; n_i_eff and I_cold use graph availability (0 for cold or collab-dropped items).
- pair_term=true: scorer input = [z_F || z_M*z_L] because z_M(u) and z_L(i) are independent, so an additive z_F alone cannot express user-item matching. Set false for the literal MLP_s(z_F).
- fusion=fixed: learned global softmax weights (candidate-independent) = the "tuned global fixed-weight" baseline.
- Collaborative dropout is item-level per step (same masked items across the batch) to simulate cold items.
- Eval is sampled (1 pos + 100 fixed negatives); Recall@10 == HR@10 (leave-one-out).

## Evaluation extras (patch 0017) - what to run for the thesis tables
- Baselines (no training): `python -m src.eval.full_rank --baseline popularity --mode sampled` (also `content`, `random`; each over all seeds).
- Full-catalog ranking (all items, history excluded, 2000 fixed test users): `python -m src.eval.full_rank --variant <v>`; `--baseline <b>`; summary: `python -m src.eval.report --full`.
- Bootstrap CIs: `python -m src.eval.report --ci [--full]`; paired non-inferiority (H5): `--ci-diff mamba afhe_LMG_adaptive --margin 0.005`.
- Significance per seed: `--compare A B`. Accuracy-vs-visibility plot: `--tradeoff` (variants afhe_cdrop0/afhe_LMG_adaptive/afhe_cdrop5/afhe_cdrop7).
- Gate evidence: `python -m src.eval.gate_counterfactual` (graph hidden -> g_G must drop). Ablations: afhe_noavail (gate without c), afhe_LMG_equal (equal sum), afhe_literal (no pair term).
- New metric gini@K = exposure inequality of recommended items (0 = equal exposure).

## Configuration architecture (patch 0022)
One file, `configs/config.yaml`, mirrors the pipeline and the thesis: Part A = stages 0-10 (seed, paths, compute, data+protocol, segments, item text/sentence-transformer,
model architecture, training, evaluation, experiment plan, reporting); Part B = profiles (machine/data-size presets); Part C = variants (ablation-matrix rows).
Each block carries a detailed comment (meaning, allowed values, thesis chapter, command, re-run note). Loader: `src/config.py` (typo and value validation, `python -m src.config`
shows the resolved config by stage, `--list` shows profiles and variants). Hard-coded defaults of scripts (sweep/efficiency variant lists, full-ranking subset size) now live in
`experiments.*` and `eval.full_*`. Reference map: `docs/OPTIONS.md`.
