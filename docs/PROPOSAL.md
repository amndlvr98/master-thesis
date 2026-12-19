# Adaptive Fusion of Heterogeneous Evidence in Sequential Recommendation for Low-Interaction and New Items: Improving Sparse-Item Ranking Quality while Preserving Overall Accuracy

**Framework:** AFHE-Rec (Adaptive Fusion of Heterogeneous Evidence for Recommendation)

*Master’s Thesis Proposal. References marked † must have their bibliographic details verified before submission.*

---

## Abstract

Sequential recommenders rank items well when behavioural evidence is plentiful, but most catalog items have few or no interactions. Such items still carry text metadata, and the user’s recent behaviour still says something about them. This thesis studies how to fuse three kinds of evidence — semantic (item text), sequential (user trajectory) and collaborative (interaction graph) — so that the fusion adapts to how much evidence exists for each candidate. AFHE-Rec represents every item by a count-weighted blend of a content prediction and a behavioural residual, scores each user–item pair with three expert scorers plus an explicit popularity prior, and combines them with a gate that is renormalised over the experts that have evidence. The gate is trained on out-of-fold scores from item-blocked cross-fitting, so it learns how experts behave on items they have never seen. A preliminary implementation study shows that text evidence is valuable but that a standard three-branch fusion fails in three specific ways, which the design addresses. A separate accuracy-only track, with no cold simulation, ranks all models on accuracy and precision and measures what the sparse-item machinery costs. Evaluation uses several datasets, full ranking, five seeds, item-clustered inference, a pre-specified non-inferiority test for overall accuracy, and analyses that separate a genuine trade-off from a model that is simply dominated: Pareto frontiers, unique hits, soft hits, and a controlled study of fusion families.

---

## 1. Problem Statement

### 1.1 Background and Research Context

Recommender systems are an essential component of modern digital platforms, including e-commerce, media streaming and information services \[1\]. Because user behaviour is sequential and dynamic, sequential recommenders model the order and evolution of interactions rather than a static profile \[2\], \[3\], \[57\]. Collaborative filtering derives recommendations from historical user–item interactions \[7\]. These data are very unevenly distributed: a few popular items receive a large share of interactions and most items receive very few. This is the long-tail problem, and it can concentrate recommendations on popular items \[29\].

Popularity is not in itself a defect, since popular items are often genuinely relevant. The concern is how far popularity dominates scoring and limits the exposure of other relevant items \[29\], \[30\]. The thesis therefore does **not** assume that recommending popular items is undesirable. It asks whether a model can rank relevant low-interaction and new items better by adaptively fusing heterogeneous evidence, without losing accuracy on the items that popularity serves well.

A related challenge is item cold-start: an item with little or no history gives collaborative models no behavioural evidence from which to learn a representation, and surveys identify this as a persistent problem that depends on side information \[28\]. The core difficulty is an **evidence imbalance**. A popular item has strong collaborative evidence \[7\]. A low-interaction or new item has weak or no collaborative evidence \[28\], yet usually still has a title, brand, category and description \[8\], \[14\]. Low interaction does not imply low information.

### 1.2 Sequential Recommendation and the Need for Multiple Evidence Sources

Sequential recommendation adds the user’s current trajectory. A sequence such as laptop → gaming mouse → mechanical keyboard → monitor carries information about intent that an item count cannot represent. SASRec \[2\] and BERT4Rec \[3\] showed the value of modelling sequential dependencies, GRU4Rec \[6\] did so with recurrent networks, and Mamba4Rec \[4\] applied selective state-space models \[5\]. Sequential modelling alone does not solve item cold-start, because the sequence model summarises the user’s recent interest but still needs a meaningful representation of each candidate item \[14\], \[28\]. This motivates three complementary sources of evidence:

- **Semantic evidence:** what the item *is* (text metadata encoded by a pretrained language model) \[8\], \[14\], \[15\];
- **Sequential evidence:** what the user currently *appears to want* (a sequence model over recent behaviour) \[2\], \[4\], \[6\];
- **Collaborative evidence:** what the *interaction structure* says about the user–item relationship (a graph model) \[7\].

### 1.3 Preliminary Evidence

A preliminary implementation study tested whether a standard three-branch fusion works. The prototype used a SASRec-style sequence branch with text input, a LightGCN branch, a pretrained text encoder and a softmax gate over the three branch scores. It ran on a 20k-user Amazon Electronics sample (statistics in Section 6.7) with 25 final runs, full-catalog ranking, one seed, two tuning trials per model and CPU training. Because the test split was inspected, the study is **exploratory**, and its intervals reflect test-user sampling only. Its observations shape the design.

| # | Observation | Evidence | Implication |
| :-- | :-- | :-- | :-- |
| 1 | Text evidence is valuable | SASRec with text beats ID-only SASRec on sparse items by +0.0019 NDCG@10 (95% interval \[+0.0014, +0.0024\]) and overall (0.0101 vs 0.0056). A 99k-parameter text-only model nearly matches a 2.9M-parameter fusion model | Semantic evidence is the most reliable asset and must be strengthened |
| 2 | Popularity is hard to beat and learned models do not represent it | Overall NDCG@10: popularity 0.0125, best fusion baseline 0.0104. All of popularity’s score comes from 66 head items (head NDCG 0.186); learned models score 0.000–0.005 there | Scoring must express a popularity prior, or head accuracy is lost |
| 3 | The gated model is worse than a concatenation fusion of the same branches | Concatenation fusion (2.93M parameters, against 2.94M for the gated model) scores 0.0104 overall and 0.0019 on sparse items, against 0.0020 and 0.0014. Removing the graph from the gated model raises it to 0.0114. Gated variants with the graph reach much lower training loss while validation stays flat | The graph, the gate and the training set-up interact. A plausible cause is that the supervised edge is visible during message passing, so the branch overfits and the gate learns to trust it; this must be diagnosed (Section 9.2) |
| 4 | Cold items are not rankable against the full catalog | Cold NDCG@10 is at or below chance (0.00037 over 12,124 items) for all runs except one at about 3× chance | Cold evaluation must separate content matching from the warm/cold calibration gap |
| 5 | The gate learns only a count function and wastes weight on missing evidence | Spearman between log(1+n) and the semantic weight is −0.83. A count-only gate equals a content-aware gate. A two-parameter rule beats the learned gate. Mean weight 0.264 goes to a masked collaborative branch on cold items | The gate must be trained on out-of-fold scores and renormalised over available experts |
| 6 | A lower overall score was not a trade-off | The gated prototype is below concatenation fusion, text-only and the no-graph variant on both overall and sparse accuracy, and its coverage of 0.89 came with NDCG@10 of 0.002 | A model dominated on both axes is a failure; trade-offs need a dominance analysis |
| 7 | The statistical protocol was too weak | Single-seed differences of 0.0005–0.0012 are within training noise. A 1% non-inferiority margin is about 12 times narrower than the interval of the accuracy comparison | Several seeds, item-clustered inference and a margin from a power analysis |
| 8 | Adaptive routing has headroom mainly on head items | A diagnostic oracle choosing the best prototype model per segment reaches overall NDCG@10 ≈ 0.0243 (1.9× popularity) but sparse NDCG@10 only ≈ 0.0038 (1.18× the best single model) | Sparse gains need better experts, not only better routing |

The observations identify three failure modes of evidence fusion:

1. **Mis-trusted evidence.** A gate trained on in-sample expert scores rewards the expert that overfits most.
2. **Missing evidence treated as zero.** A masked expert contributes a zero score yet keeps gate weight, which silently down-scores the items the thesis targets.
3. **Miscalibrated popularity.** Unit-normalised scoring cannot express a popularity prior, so sparse-item gains cannot be traded against head accuracy in a controlled way.

### 1.4 Research Gap and Central Question

Current research offers strong individual tools: sequential models \[2\], \[3\], \[4\], \[6\]; graph collaborative filtering \[7\]; pretrained language models for items \[14\], \[15\], \[17\]; text–ID hybrids \[8\], \[9\], \[10\]; gated fusion \[18\], \[19\], \[20\]; cold-start learners \[21\], \[22\], \[23\]; long-tail sequential models \[25\], \[26\], \[27\]; and popularity-bias methods \[29\]–\[34\]. However, the usefulness of each evidence source differs from candidate to candidate:

| Candidate | Semantic evidence | Sequential evidence | Collaborative evidence |
| :-- | :-- | :-- | :-- |
| Popular laptop | Strong | Strong | Very strong |
| Low-interaction (tail) keyboard | Strong | Strong | Weak |
| New smartwatch (cold-start) | Strong | Strong | Unavailable |

Existing hybrids combine text and ID evidence with fixed rules or content-conditioned weights \[8\], \[9\], \[20\]. They typically do not (i) route among evidence sources using explicit availability and measured reliability, (ii) train the router on scores from experts that have never seen the item, (iii) calibrate a popularity prior separately from relevance, or (iv) certify that overall accuracy is preserved. The central question is therefore:

**Can an availability-aware, cross-fitted, popularity-calibrated fusion of semantic, sequential and collaborative evidence improve ranking quality for low-interaction and new items in sequential recommendation, while keeping overall accuracy within a pre-specified non-inferiority margin of the strongest baseline?**

### 1.5 Core Research Idea

AFHE-Rec combines:

- a **frozen, whitened text encoder** that gives every item a semantic vector \[15\], \[16\];
- a **hierarchical content-shrinkage item representation** that moves continuously from pure content (cold items) to pure behavioural embedding (head items);
- three **experts** that each score a user–item pair: semantic, sequential (GRU, SASRec or Mamba, chosen on validation) and collaborative (a leak-free LightGCN);
- an explicit **popularity prior** with controllable strength γ;
- a **gate** renormalised over the experts that have evidence and conditioned on availability and measured reliability;
- **item-blocked cross-fitted training** of the gate, and a **non-inferiority-constrained operating point** for γ.

For each pair (u, i) the model produces calibrated expert scores, the gate weights the available experts, and one fused score ranks the candidate:

```
s(u,i) = γ · b(i) + Σ_{k ∈ A(i)} g_k(u,i) · ( α_k · s_k(u,i) + β_k )
```

Here A(i) is the set of experts with evidence for item i, g is a softmax over A(i), α\_k and β\_k are learned calibration parameters, and b(i) is the prior. The experts are scorers inside one fusion that produces one list, not three recommenders producing three lists.

### 1.6 Practical Example

Consider a user with the sequence MacBook → AirPods → iPhone and a new candidate, an Apple Watch, with very few interactions. The semantic expert recognises that its text belongs to the same product ecosystem. The sequential expert indicates recent interest in similar devices through the item’s content-based embedding. The graph expert has no edges for it and is excluded for this item. The gate therefore weights only the semantic and sequential experts, and the prior contributes a category-level popularity estimate predicted from its text. A relevant new item can compete on its content and on the user’s trajectory without a manual boosting rule. The example is illustrative; the actual behaviour is an empirical question (Section 7.18).

### 1.7 Scope of Claims

- The data record **observed interactions under platform exposure**, not true preference. The thesis claims improvement in *offline ranking quality of observed future interactions*, not user desire or real-world visibility \[30\], \[35\].
- Visibility is operationalised through ranking and exposure metrics on recommendation lists. Real visibility gains require online experiments, which are out of scope.
- Cold-start is studied through **simulated** cold items (interactions removed from training) and **organic** new items (items that first appear after a time cutoff). Neither equals a production launch.
- Results come from text-rich domains and may not hold where item text is poor.
- Results on data used to design the method are exploratory. Confirmatory claims use fresh data and a protocol frozen beforehand (Section 9.8).

---

## 2. Literature Review

### 2.1 Sequential Recommendation

Sequential recommenders model preferences as an ordered sequence of interactions. GRU4Rec used recurrent networks for session-based recommendation \[6\]; SASRec introduced self-attention \[2\] and BERT4Rec bidirectional Transformers with masked-item prediction \[3\]; surveys document these architectures \[57\]. Mamba4Rec applies selective state-space models, which process sequences in linear time \[4\], \[5\]. Two lessons matter here. Reported gains depend strongly on training details: a replicability study showed BERT4Rec is often under-trained \[42\], and a full cross-entropy loss makes SASRec competitive with or better than BERT4Rec \[41\]. And with short histories (about 6–8 interactions in this thesis) the efficiency advantage of state-space models is limited, so the sequence encoder is treated as replaceable and chosen on validation.

### 2.2 Graph-Based Collaborative Filtering

LightGCN simplifies graph convolution for collaborative filtering by removing feature transformation and nonlinearity \[7\]. It is strong for items with many interactions but transductive: an item with no edges has no learned embedding. A further issue arises inside a next-item model. If the supervised edge is visible in the graph during message passing, the branch can reconstruct the label from the graph. Link-prediction practice avoids this by splitting training edges into disjoint message-passing and supervision sets, and the same discipline is needed here.

### 2.3 Language Models and Semantic Recommendation

Pretrained language models extract semantic representations from item text \[17\]. Approaches reformulate recommendation as language processing \[12\], learn transferable text-based item representations \[8\], \[9\], represent items purely as text \[10\], generate semantic identifiers \[11\], or tune large language models for recommendation \[13\]. Modality-based item encoders can be competitive with ID-based ones \[14\]. In AFHE-Rec the language model is a **frozen feature extractor**: embeddings are computed once offline, which keeps cost low and provides evidence when collaborative signals are sparse \[15\], \[16\]. Raw sentence embeddings are anisotropic, so whitening fitted on training items is applied \[8\]. End-to-end fine-tuning of large language models is excluded for cost reasons \[13\].

### 2.4 Text–ID Hybrids and Fusion

UniSRec combines text-based sequence representations (parametric whitening, mixture-of-experts adaptors) with ID embeddings \[8\]; VQ-Rec maps text embeddings to discrete codes to reduce text–ID coupling \[9\]. Gated multimodal units learn input-dependent weights \[20\], and multi-gate and sparsely gated mixtures of experts use learned gates over experts \[18\], \[19\]. Other fusion operators include concatenation, additive pooling, factorisation machines \[68\], products of experts \[67\], rank fusion \[65\] and stacking with a second-stage ranker \[43\], \[70\]. Adaptive fusion is therefore established. What is typically missing is (i) weights conditioned on explicit availability and measured expert reliability, (ii) a gate trained on out-of-fold scores so it cannot reward overfit experts, (iii) a popularity prior outside the normalised experts, and (iv) a controlled comparison of fusion operators on the same experts. The thesis presents its contribution as an empirical study of when such fusion helps.

### 2.5 Item Cold-Start and Long-Tail Sequential Recommendation

Cold-start surveys emphasise side information such as text, metadata and knowledge graphs \[28\]. DropoutNet trains with randomly dropped collaborative inputs so the model learns to use content \[21\]. Heater and ALDI learn content-to-behaviour mappings that supply embeddings for cold items, ALDI by distilling from warm behavioural embeddings \[22\], \[23\]; CLCRec uses contrastive learning \[24\]. For long-tail items and users in sequential recommendation, CITIES infers tail-item embeddings from context \[25\], MELT mutually enhances long-tailed users and items \[26\], and LLM-ESR adds language-model embeddings with dual-view modelling and retrieval-augmented self-distillation \[27\]. Industrial systems also handle new items by exploration \[50\] and multi-stage pipelines \[49\]; exploration needs live feedback and is out of scope. Two points are central. Input masking leaves an item’s trained parameters in the model, so it only approximates true cold-start, which motivates item-blocked cross-fitting. And a content-derived embedding is useful only if cold items are scored on a scale comparable to warm items, so cold-start is a calibration problem as much as a representation problem.

### 2.6 Popularity Bias, Calibration and Sampled Objectives

Surveys describe popularity, exposure, selection and feedback-loop biases \[29\], \[30\]. Observed interactions are *missing not at random* \[35\]. Inverse-propensity methods need propensities that are unavailable here and can down-weight accurate popular predictions \[31\]. Causal and counterfactual approaches (PDA, MACR) control the influence of popularity at inference \[33\], \[34\]. Sampled negatives drawn from a non-uniform distribution bias scores unless corrected, for example by logQ correction \[32\], and for catalogs of 10⁴–10⁵ items a full softmax avoids the issue \[41\]. Popularity should therefore be represented explicitly and controllably, and the training objective should not distort it.

### 2.7 Evaluation Pitfalls and Statistics

Sampled-negative metrics can be inconsistent with full-ranking metrics \[36\]; offline splits can leak future information \[37\]; weak or unequally tuned baselines and inconsistent protocols can inflate claimed progress \[38\], \[39\], \[40\]. Because only the logged item is credited, a relevant unlogged item counts as a miss and tail items are under-credited \[35\]. Single runs cannot separate effects from training noise, and non-significance is not evidence of equivalence \[51\]. Stacked generalisation and cross-fitting train a second-level model on out-of-fold predictions so it does not learn from in-sample fit \[43\], \[44\]; empirical-Bayes shrinkage combines a group-level prior with item-level evidence according to the amount of data \[45\]; and calibration aligns scores from different models to a common scale \[46\]. The thesis applies these tools in a recommendation setting.

### 2.8 Research Gap and Comparative Analysis

Existing work provides strong specialised components but no single approach combines candidate-level, availability-aware routing among semantic, sequential and collaborative evidence; out-of-fold training of that router on genuinely unseen items; a content-shrunk item representation covering both cold and low-interaction items; a separate controllable popularity prior; and a statistically certified accuracy-preservation criterion.

| Paradigm / Model | Evidence | Sequential | Graph | Text | Adaptive fusion | Sparse / cold strategy | Popularity prior |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| SASRec \[2\], BERT4Rec \[3\], GRU4Rec \[6\] | ID sequences | Yes | No | No | No | None; new items have no ID embedding | Implicit |
| Mamba4Rec \[4\] | ID sequences | Yes (SSM) | No | No | No | Same ID-sparsity weakness | Implicit |
| LightGCN \[7\] | Interactions | No | Yes | No | No | No embedding for items without edges | Implicit |
| P5 \[12\], TALLRec \[13\], TIGER \[11\] | Text / semantic IDs | Partial | No | Yes | No | Strong for new items; high compute | Implicit |
| UniSRec \[8\], VQ-Rec \[9\], Recformer \[10\] | Text (+ ID) | Yes | No | Yes | Fixed combination | Text gives cold signal; no availability routing | Implicit |
| DropoutNet \[21\], Heater \[22\], ALDI \[23\] | Content + CF | No | No | Content features | No | Content-to-behaviour mapping | Not separate |
| CITIES \[25\], MELT \[26\], LLM-ESR \[27\] | ID sequences (+ LLM) | Yes | No | LLM embeddings (LLM-ESR) | No | Targeted at long-tail items | Not separate |
| MMoE \[18\], GMU \[20\] | Multi-input | No | No | Varies | Task- or content-conditioned gate | General fusion | None |
| IPS, PDA, MACR, logQ \[31\]–\[34\] | Interactions | Varies | Varies | No | Static or counterfactual | Control of popularity influence | Explicit or counterfactual |
| **AFHE-Rec** | Semantic + sequential + collaborative | Yes (encoder-agnostic) | Yes (leak-free) | Yes (frozen, whitened) | **Availability- and reliability-aware gate, cross-fitted** | **Hierarchical content shrinkage; item-blocked cross-fitting** | **Explicit, content-aware, controllable (γ)** |

---

## 3. Necessity and Significance of the Research

### 3.1 Scientific Significance

The thesis addresses a concrete methodological question: how should heterogeneous evidence sources be weighted when the evidence available differs from item to item? It tests the answer against strong controls (tuned fixed-weight fusion, a hand-written count rule, an oracle router, other fusion operators) and asks whether the learned gate behaves systematically or collapses to a function of popularity. The preliminary evidence (Section 1.3) shows that a standard implementation fails in specific, diagnosable ways, and explaining and repairing those failures is itself a contribution. A well-documented negative or mixed result is valid.

### 3.2 Methodological Significance

Many recommendation studies are weakened by sampled metrics, weak or unequally tuned baselines, single runs, and claims such as “no loss of accuracy” without a test \[36\], \[38\]–\[40\]. The thesis applies a pre-specified analysis plan: full-ranking evaluation on several datasets, five seeds, item-clustered two-level bootstrap, multiple-comparison control, a non-inferiority test with a margin from a power analysis, and diagnostics that separate poor routing from poor experts and a trade-off from a dominated model.

### 3.3 Practical Significance

In e-commerce, new and long-tail products usually have complete text metadata even when they have no interaction history \[28\]. A model that uses this metadata and knows when to trust it could rank relevant new items better without hand-crafted boosting rules, while an explicit popularity prior protects accuracy on head items. Production systems pair content-based retrieval with exploration \[49\], \[50\]; this thesis studies the content-and-sequence part offline and reproducibly.

### 3.4 Organisational and Economic Significance

Better ranking of relevant low-interaction and new items can improve catalog coverage and discoverability, while the non-inferiority test guards against harming overall accuracy \[29\]. These benefits are potential and are not measured here; business outcomes require online evaluation.

### 3.5 Dissemination Plan

The work targets a peer-reviewed journal in recommender systems and information retrieval, for example ACM Transactions on Recommender Systems†, User Modeling and User-Adapted Interaction, Information Processing & Management, Expert Systems with Applications, or Knowledge-Based Systems, with RecSys, CIKM or SIGIR as conference alternatives. Scope and policies must be checked for each venue. Readiness requires at least three datasets, recent long-tail and cold-start baselines, five seeds, ablations, efficiency measurements, case studies, and public code and splits. Acceptance cannot be guaranteed, so the work is framed so that either a positive or a carefully analysed mixed result is publishable (Section 9.10).

---

## 4. Research Objectives and Aspects of Innovation

### 4.1 Main Objective

To design and experimentally evaluate AFHE-Rec, an availability-aware adaptive fusion framework that integrates semantic, sequential and collaborative evidence, in order to improve offline ranking quality for low-interaction and new items in sequential recommendation while preserving overall ranking accuracy within a pre-specified non-inferiority margin.

### 4.2 Specific Objectives

1. Build and validate strong baselines (popularity, ID-only sequential, graph, text-based, fusion controls) that meet published reference performance before any new claim is made \[2\], \[4\], \[6\], \[7\], \[40\].
2. Extract frozen, whitened semantic item representations from text metadata with pretrained encoders of increasing quality \[15\], \[16\].
3. Construct a hierarchical content-shrinkage item representation that gives every item, cold or warm, a calibrated embedding whose behavioural part is weighted by the amount of evidence \[45\].
4. Build three experts (semantic, sequential, and a leak-free collaborative expert) and an explicit content-aware popularity prior \[7\], \[32\].
5. Implement an availability-masked, reliability-aware, calibrated gate over the experts \[18\], \[20\], \[46\].
6. Train the gate on out-of-fold scores from item-blocked cross-fitting, so that it learns how the experts behave on genuinely unseen items \[21\], \[43\], \[44\].
7. Define an operating-point rule that maximises sparse-item quality subject to a statistically certified bound on overall accuracy \[51\].
8. Evaluate on Head, Mid, Tail, Few-shot and Cold segments defined from training counts only, under two ranking pools, on at least three datasets \[28\], \[47\].
9. Test the pre-specified hypotheses and primary endpoints (Sections 5.3 and 5.4).
10. Analyse gate and expert behaviour: routing regret, agreement with the best expert, knock-out faithfulness, warm-up curves and history-length effects (Section 7.18).
11. Run ablations that isolate each design choice, including an accuracy-only reference family, and report computational cost (Sections 7.16 and 8).
12. Decide whether a lower overall score is a genuine trade-off or a failure, using Pareto-dominance and frontier analysis, and measure relevance beyond the single logged target with unique hits, soft hits, popularity-debiased metrics and judged relevance (Section 7.19).
13. Run a controlled fusion-family study on the same three experts, so that the effect of the fusion operator, the weighting, the handling of missing evidence and the training scheme can be separated (Section 7.13).
14. Attribute performance to the experts (Shapley values over the expert-subset lattice, complementarity and an error taxonomy) in order to decide which component of the architecture to improve (Section 7.18).
15. Run a separate accuracy-only track, without cold simulation, for all models: rank them on accuracy and precision, identify which inputs, architectures, objectives and ensembling raise accuracy, and measure the accuracy price of the sparse-item mechanisms (Section 8).

### 4.3 Aspects of Innovation

The thesis is an empirical study that combines known components in a new, carefully evaluated way. “Novel” means to the author’s knowledge and must be confirmed in the literature review.

| ID | Contribution | Closest existing work | What is new | Preliminary evidence |
| :-- | :-- | :-- | :-- | :-- |
| **I1** | **Item-blocked, cross-fitted gate training.** Items are split into folds. Experts for fold f are retrained with all fold-f items removed (no ID training, no graph edges). The gate learns from their out-of-fold scores | DropoutNet \[21\] (random input dropout); stacked generalisation and cross-fitting \[43\], \[44\] | Genuinely held-out items rather than masked inputs, so the gate sees the true warm/cold score gap and never rewards overfit experts | Gate trusted an overfit branch; a cold flag that never varied in training |
| **I2** | **Availability-masked, reliability-aware, calibrated gate.** Softmax over available experts only; expert scores pass through a learned affine calibration conditioned on reliability features, including the out-of-fold reliability of the expert in the item’s count bin | MMoE, GMU, sparsely gated MoE \[18\], \[19\], \[20\] | Fusion conditioned on explicit availability and measured reliability, with correct renormalisation | 0.264 mean weight on a masked expert; gate equal to a count function |
| **I3** | **Hierarchical content-shrinkage item representation.** ē = μ(text) + λ(n)·δ with λ = n / (n + κ): an empirical-Bayes bridge from cold to head | Content-to-embedding mapping \[22\], \[23\]; shrinkage \[45\]; CITIES \[25\] | One principled mechanism for cold and low-interaction items, with the posterior weight exposed to the gate | 86% of items have 20 or fewer training interactions |
| **I4** | **Popularity-calibrated scoring with a non-inferiority-constrained operating point.** An explicit prior b(i) outside the normalised experts, scaled by γ, with γ chosen to maximise sparse quality subject to a bootstrap bound on overall accuracy | logQ, PDA, MACR \[32\], \[33\], \[34\] | Turns the title’s trade-off into a constrained, certified selection; a content-predicted prior gives cold items a non-zero popularity estimate | Head NDCG 0.003 against 0.186 for popularity |
| **I5** | **Leak-free collaborative expert.** LightGCN with disjoint message and supervision edges, self-loop adjacency and feature-initialised item nodes | LightGCN \[7\]; link-prediction edge splits | A correct collaborative expert for next-item prediction (mainly corrective) | Removing the graph raised the gated model 5.7× |
| **I6** | **Evaluation contributions.** Dominance and frontier analysis, unique hits, soft hits, routing regret, knock-out faithfulness, dual cold pools, seed-aware item-clustered inference, and a controlled fusion-family study | Standard offline evaluation | Separates a trade-off from a dominated model, poor routing from poor experts, and the fusion operator from the training set-up | The gate hypotheses failed with no way to explain why |

### 4.4 Scope Tiers: Core and Extended Work

The design has many components, and a thesis is clearer when its main claim does not depend on all of them. The tiers below are fixed now and repeated in the experiment registry used for pre-registration (Section 9.8).

| Tier | Contents | Rule |
| :-- | :-- | :-- |
| **Core** (carries the main claims) | I1–I4 and I6; diagnostic phase; datasets A and B plus reference dataset R; splits S1 and S2; baselines: popularity, kNN, calibration and boosting baselines, GRU4Rec, SASRec, LightGCN, SASRec with text, content-only, one cold-start generator (ALDI or Heater), one long-tail model (LLM-ESR or CITIES), UniSRec; fusion-family members F0, F2, F4, F5, F6, F7, F13, F14; the accuracy-only track of Section 8 for all core models, with core ablations IN1, IN2, AR1, AR2, OB1, OB3, OB6, DA4, EN1, EN2, EN3 and PP2; accuracy-only variants AO0–AO3, AO8, AO14, AO17, AO19, AO20, AO22, AO27; gate analysis, warm-up curves, history-length strata, expert-subset lattice and error taxonomy; dominance, complementarity and debiased-metric analyses; H1–H8 and H10; P1–P4 | All completed and reported. The thesis claims are stated only for this tier |
| **Required infrastructure** | I5 (leak-free collaborative expert), needed for a valid full model and for H2; seeds, tuning budget, power analysis | Completed before the core experiments are interpreted |
| **Extended** | Dataset C; Mamba, BERT4Rec, VQ-Rec, Recformer, TIGER, MELT, CLCRec; LLM-based embedding encoder; remaining fusion-family members (F1, F3, F8–F12, F15, F16) and accuracy-only variants, and the remaining accuracy-track ablations (Section 8.6); category-blocked folds; substitute/complement analysis; text-field and cold-in-history ablations; soft-hit, future-window and judged-relevance analyses; cross-dataset synthesis; H9–H18 where they depend on these | Added only after the core gates are passed. Any extended item not completed is listed as a limitation or future work. It is not dropped silently, and the thesis does not depend on it |

---

## 5. Research Questions and Hypotheses

### 5.1 Main Research Question

Can availability-aware, cross-fitted, popularity-calibrated fusion of semantic, sequential and collaborative evidence improve ranking quality for low-interaction and new items in sequential recommendation while preserving overall accuracy?

### 5.2 Secondary Research Questions

- **RQ1:** Does adding text evidence improve quality, especially on sparse items, for GRU, SASRec and Mamba encoders, and does a stronger text encoder increase the benefit \[14\], \[16\]?
- **RQ2:** Does a leak-free collaborative expert add value beyond semantic and sequential evidence \[7\]?
- **RQ3:** Does renormalising the gate over available experts improve cold and few-shot ranking?
- **RQ4:** Does item-blocked cross-fitting produce a better gate than in-sample training or random input masking \[21\]?
- **RQ5:** Does hierarchical content shrinkage improve few-shot and tail items over ID-only and hard-switch representations \[45\]?
- **RQ6:** Does the learned gate outperform a tuned fixed-weight fusion and a hand-written count rule, and does it learn more than item popularity?
- **RQ7:** Does a content-aware popularity prior with a constrained γ let the model preserve overall accuracy while improving sparse items \[32\]–\[34\]?
- **RQ8:** Does the configuration locked on a development dataset transfer to other datasets without retuning?
- **RQ9:** Is a lower overall score ever a genuine trade-off for better sparse-item quality, or is the model simply dominated by another model on both axes?
- **RQ10:** How much of the measured accuracy gap reflects relevant but unlogged items, and does the model retrieve sparse hits that other models miss?
- **RQ11:** Do the three experts complement or duplicate each other, and which one should be improved?
- **RQ12:** Which part of fusion matters: the operator, the weighting, the handling of missing evidence, or how the weights are trained?
- **RQ13:** How does the amount of training data change the benefit of adaptive fusion?
- **RQ14:** Are the conclusions robust to the metric, the cut-off K and the popularity-debiasing assumption?
- **RQ15:** When only accuracy and precision matter (no cold simulation, no sparse-item machinery), which models and fusion families beat which others, and how stable is the ranking across datasets and seeds?
- **RQ16:** Which inputs, architectural choices, training choices and ensembling raise accuracy and precision the most?
- **RQ17:** What is the accuracy price of the sparse-item mechanisms relative to the best accuracy-only model?

### 5.3 Hypotheses

Each hypothesis has a falsifiable criterion, and null results are reported. H1–H9 are confirmatory; H10 is a secondary confirmatory hypothesis tested as an intersection–union (non-dominance on both axes); H11–H22 are pre-registered but exploratory and use Benjamini–Hochberg control; H23 is a secondary confirmatory hypothesis on the accuracy cost of the sparse-item mechanisms.

| ID | Hypothesis | Status | Tested in |
| :-- | :-- | :-- | :-- |
| H1 | Text input outperforms ID-only input on the Sparse aggregate (Tail ∪ Few-shot ∪ Cold) for GRU, SASRec and Mamba encoders | Confirmatory (A, B, C) | 7.16 (X1, X2) |
| H2 | With the leak-free collaborative expert, the full model is at least as good as the model without it on overall NDCG@10 and on Sparse | Confirmatory (A, B) | 7.16 (E1–E5) |
| H3 | The availability-masked renormalised gate beats the unmasked gate on Cold, in both ranking pools | Confirmatory (A, B) | 7.16 (G1) |
| H4 | The item-blocked cross-fitted gate beats the in-sample gate and the random-masking gate on Cold and Few-shot | Confirmatory (A, B) | 7.16 (G5, G6, G10) |
| H5 | Hierarchical shrinkage beats ID-only and the hard switch (ID if n ≥ 1) on Few-shot and Tail | Confirmatory (A, B) | 7.16 (R1–R3) |
| H6 | The learned content-aware gate beats the best count-rule gate (with prior) on Sparse, and beats the count-only learned gate | Confirmatory (A, B) | 7.13, 7.16 (G2–G4) |
| H7 | Routing regret is lower for the learned gate than for the rule gate, and gate weights agree with “which expert is best” more often than chance and than the rule | Confirmatory (A, B) | 7.18 |
| H8 | At the operating point γ\*, AFHE-Rec improves Sparse Recall@50 over the strongest baseline given the same prior, while overall and warm-macro NDCG@10 are non-inferior within margin δ | Confirmatory (A, B, C) | 7.10, 5.4 |
| H9 | The locked configuration retains its advantage on datasets it was not tuned on | Confirmatory (B, C) | 9.8 |
| H10 | **Non-dominance.** At γ\*, AFHE-Rec is not Pareto-dominated by any baseline on (overall NDCG@10, Sparse Recall@50), and it Pareto-dominates the concatenation family F0 and F4 | Secondary confirmatory | 7.19(a) |
| H11 | **Exposure bias.** AFHE-Rec’s advantage over the strongest baseline on Sparse is at least as large under popularity-debiased metrics (stratified recall; SNIPS with ρ ∈ {0.5, 1}) as under raw Recall@50 | Exploratory | 7.19(c) |
| H12 | **Complementarity.** On Sparse targets, AFHE-Rec’s unique-hit rate against the strongest baseline exceeds the baseline’s against AFHE-Rec, and the oracle union of the experts exceeds each expert alone | Exploratory | 7.19(b) |
| H13 | **Relevant alternatives.** AFHE-Rec’s soft-hit lift on Sparse targets exceeds the baseline’s, and the judged relevance of its recommended-but-unlogged sparse items is higher | Exploratory (extended) | 7.19(d), (f) |
| H14 | **Data scale.** The relative Sparse gain of adaptive fusion over the strongest single-evidence or concatenation model shrinks as the training fraction grows (25%, 50%, 100% of users) but stays positive at 100%, while absolute accuracy rises | Exploratory | 8.7 (AO27) |
| H15 | **Gate × training scheme.** A learned gate beats global weights only under out-of-fold training: the gate-minus-global difference is larger under out-of-fold than under in-sample training | Exploratory | 7.13 |
| H16 | **Availability information.** Concatenation with availability flags and counts (F4) closes at least half of the Cold and Few-shot gap between plain concatenation (F0) and gated fusion | Exploratory | 7.13 |
| H17 | **Graph contribution.** After the leak-free design, the Shapley value of the collaborative expert is non-negative in every fusion family; any family where it is negative is reported | Exploratory | 7.13, 7.18 |
| H18 | **Metric robustness.** The conclusions of P1 and P3 have the same sign in at least 80% of the cells of the grid K ∈ {10, 20, 50, 100} × {NDCG, Recall, MPR} | Exploratory | 7.14 |
| H19 | Text helps accuracy. In the accuracy-only track, text-augmented and hybrid sequential models beat their ID-only counterparts on overall NDCG@10 and Recall@20 on at least two datasets | Exploratory | 8.6 (IN1, IN2) |
| H20 | Fusion pays on accuracy. The best fusion or AFHE accuracy-only variant beats the best single-evidence model (ID sequential, text-only or graph) on overall NDCG@10 | Exploratory | 8.3, 8.5 |
| H21 | Ensemble headroom. A seed ensemble, a model average or a stacked ensemble of the top models beats every single model, which quantifies the headroom above single-model accuracy | Exploratory | 8.6 (EN1–EN3) |
| H22 | Rank stability. The accuracy ranking of models is consistent across datasets and across seeds (Kendall τ ≥ 0.6) | Exploratory | 8.5 |
| H23 | Price of the sparse-item mechanisms. The overall NDCG@10 of the full AFHE-Rec at γ\* is within δ of the best non-collapsed accuracy-only model (AFHE accuracy-only family or fusion family) | Secondary confirmatory (A, B) | 8.7, 8.9 |

### 5.4 Primary Endpoints (per dataset)

| ID | Endpoint | Test |
| :-- | :-- | :-- |
| P1 | **Sparse Recall@50** (full-catalog pool) at γ\*, AFHE-Rec vs the strongest baseline (including the calibration, boosting and prior-augmented baselines) | Paired superiority |
| P2 | **Cold Recall@20** in the cold-only pool, AFHE-Rec vs the strongest baseline | Paired superiority |
| P3 | **Accuracy preservation:** overall NDCG@10 and warm-macro NDCG@10 (equal-weight mean over Head, Mid, Tail and Few-shot), each against the strongest baseline among all baselines including popularity | Non-inferiority within δ for **both** (intersection–union test) |
| P4 | Routing regret, learned gate vs rule gate | Paired superiority |

The cut-offs (K = 50 for Sparse, K = 20 for the cold-only pool, K = 10 for accuracy) are fixed now and are not changed after results are seen. In the preliminary study, Sparse NDCG@10 was only 0.002–0.003 and cold NDCG@10 was at chance, so a top-10 metric has almost no resolving power on sparse items, while Recall@50 and Recall@20 still move when a model goes from hopeless to the top few percent. Overall NDCG@10 is dominated by the Head (99.7% of popularity’s score came from 66 items), so P3 adds a macro average that gives every warm segment equal weight.

**Secondary endpoints (descriptive or exploratory):** Sparse NDCG@20, Recall@100, mean percentile rank, cold-to-warm ranking probability, Head and Mid non-inferiority guardrails, sparse hits per 10,000 users, sparse precision, target log-likelihood and curves over K (Section 7.14).

### 5.5 Diagnostic Questions

The study must be able to answer the following questions in order to decide how the model should be read and improved.

| ID | Question | Why it matters | Answered in |
| :-- | :-- | :-- | :-- |
| DQ1 | Is a lower overall score a trade-off or a failure? | The gated prototype was dominated by concatenation on both overall and sparse accuracy | Dominance and frontier (7.19a) |
| DQ2 | Does the offline metric under-credit tail recommendations? | Logged interactions are skewed toward exposed, popular items | Debiased metrics; soft hits (7.19c, d) |
| DQ3 | Do the experts and models find different hits? | Fusion can only help if the evidence is complementary | Unique hits; oracle union (7.19b) |
| DQ4 | Does the gain come from the fusion mechanism or from training choices? | The same branches scored 0.0104 and 0.0020 under two fusion set-ups | Fusion-family study; accuracy-track ablations (7.13, 8) |
| DQ5 | Does the graph help, harm or get ignored, and why? | The graph hurt the gated model but not concatenation | Expert-subset lattice and Shapley values (7.13); diagnostic D8 |
| DQ6 | Does the amount of training data change the answer? | The preliminary sample was small and its item graph thin | H14; AO27 |
| DQ7 | Where does the accuracy come from, and which segments carry it? | 99.7% of popularity’s score came from 66 head items | Segment decomposition; exposure and hit-share tables (7.14) |
| DQ8 | Does the answer depend on the metric or K? | Top-10 metrics had almost no resolution on sparse items | H18; K-curves (7.14) |
| DQ9 | Is the cold failure a calibration gap or poor content matching? | Cold NDCG@10 was at chance in the full-catalog pool | Offset baselines; CWP; two pools (7.12, 7.14) |
| DQ10 | Does the ranking of models hold across datasets and seeds? | Single-seed differences were within training noise | Five seeds; Section 7.21 |
| DQ11 | Which models win on accuracy alone, and does that ranking match the sparse-item ranking? | Accuracy and sparse quality may reward different models | Accuracy-only track and combined frontier (8.9) |

---

## 6. Data and Experimental Protocol

### 6.1 Datasets

| ID | Dataset | Role | Reason |
| :-- | :-- | :-- | :-- |
| A | Amazon Reviews 2023, Electronics \[47\] | Primary, development | Text-rich domain with an extreme long tail |
| B | A second Amazon 2023 category with a different text profile (for example Beauty & Personal Care, Sports, or Home & Kitchen) \[47\] | Confirmatory replication | Tests transfer and a different share of items with descriptions |
| C | One non-Amazon dataset with natural item churn and item text (for example H&M articles, or MIND news†) | External validity, organic new items | Real arrival of new items beyond Amazon |
| R | Amazon Beauty (2018 5-core, as used in Mamba4Rec, UniSRec and VQ-Rec) \[4\], \[8\], \[9\] | Reference benchmark only | Baseline numbers can be compared with published ones (diagnostic D0) |

Interactions are implicit-feedback logs ordered by timestamp. Dataset versions, filtering rules and counts of removed users and items are reported.

### 6.2 Preprocessing

- An **iterative 5-core is applied to the final sample**, and users are never capped after the core. (Capping users after the core thins item degrees: in the preliminary study 86% of items ended with 20 or fewer training interactions.) If a category is too large, users are sampled before the core, or a time window is used, and the core is re-applied.
- At least 100k users are targeted on dataset A when a GPU is available. More users shrink all confidence intervals and make the non-inferiority margin testable.
- Interactions are ordered by timestamp with a documented tie-break; repeated user–item pairs are removed; the share of timestamp ties is reported.

### 6.3 Splits and Cold-Start Simulation

| Split | Definition | Purpose |
| :-- | :-- | :-- |
| S1 | Per-user chronological leave-one-out (last = test, second-to-last = validation, the rest = training) with randomly held-out cold items. All interactions of held-out cold items are removed from the training graph, ID training and validation. Validation-cold and test-cold items are disjoint | Controlled comparison |
| S2 | **Organic new-item split.** A global time cutoff T. Items whose first interaction is after T are genuinely new. Test targets are interactions after T | Removes the “random cold item” threat to validity |
| S3 | Global temporal split without a new-item focus | Leakage sensitivity \[37\] |

Cold items may appear as test targets and inside input histories, where they are represented by content only. Validation-cold items are excluded from the test Cold segment, and items with no training interactions for other reasons form a separate stratum. After model selection on validation, the experts are refit on training plus validation for the test run, using the epoch count chosen on validation.

### 6.4 Item Segmentation

Segments are defined from **training counts only** and are frozen before any model is trained.

| Segment | Definition |
| :-- | :-- |
| Head | Smallest set of top items covering 25% of training interaction mass |
| Mid | Next 25% of interaction mass |
| Tail | Remaining items with n ≥ 6 |
| Few-shot | 1 ≤ n ≤ 5 |
| Cold | n = 0 |
| Sparse aggregate | Tail ∪ Few-shot ∪ Cold |

Each segment must hold at least 300 items and 1,000 test targets; otherwise segments are merged. Absolute count thresholds (5, 20, 100) are reported as a sensitivity analysis. Segments with few items carry item-clustered intervals.

### 6.5 Ranking Pools and Chance Levels

- **Full-catalog pool:** each target is ranked against all items, with the user’s training history excluded. It measures content matching and warm/cold calibration together.
- **Cold-only pool:** a cold target is ranked against all cold items only (the standard cold-start protocol). It measures content-matching quality.
- Chance levels are printed next to every segment table. For example, random NDCG@10 over 12,124 items is 0.00037.

### 6.6 Text Metadata

Item text is built from title, brand, category path and description only. Review text, also-bought and also-viewed fields, and any field derived from other users’ behaviour are excluded, so collaborative information cannot leak into the semantic branch. Category path is placed first in the template. Field coverage and length distribution are reported. In the preliminary sample, title and brand covered 100% of items, categories 95.4% and description 60.7%, so text-quality features are part of the model.

### 6.7 Preliminary Dataset Statistics

Statistics of the 20k-user Amazon Electronics sample used in the preliminary study (a 10% raw user sample, 5-core, then capped at 20,000 users):

| Quantity | Value |
| :-- | :-- |
| Users / items / interactions | 19,980 / 12,124 / 163,924 |
| Interactions per user / per item | 8.2 / 13.5 |
| Density | 0.068% |
| Held-out items | 606 test-cold, 242 validation-cold, 102 with no training interactions for other reasons |
| Text | Mean 494.6 characters; encoder all-MiniLM-L6-v2 (384-d), mean 118 tokens, none truncated |

| Segment | Items | Share of items | Test targets | Share of targets |
| :-- | --: | --: | --: | --: |
| Head (>100) | 66 | 0.5% | 1,340 | 6.7% |
| Mid (21–100) | 950 | 7.8% | 4,312 | 21.6% |
| Tail (6–20) | 5,266 | 43.4% | 6,398 | 32.0% |
| Few-shot (1–5) | 4,892 | 40.3% | 6,277 | 31.4% |
| Cold (0) | 950 | 7.8% | 1,653 | 8.3% |
| Sparse aggregate | — | — | 14,328 | 71.7% |

The long tail is extreme, and a Head of 66 items gives noisy estimates. These observations motivate the mass-based segments of Section 6.4 and the larger samples of Section 6.2.

---

## 7. Core Methodology and Architectural Framework

This section has three parts. **Part I (7.1–7.11)** defines the model: representation, experts, prior, gate, training, operating point and inference. **Part II (7.12–7.15)** defines the experimental design: baselines, the fusion-family study, metrics and statistics. **Part III (7.16–7.21)** defines the ablations and analyses used to understand the model: the ablation program, a pointer to the accuracy-only track of Section 8, behaviour analyses, relevance beyond the single logged target, analytical properties, and cross-dataset synthesis.

### 7.1 Design Principles

1. **Evidence, not boosting:** non-collaborative evidence competes fairly; no item is promoted by a manual rule.
2. **Match users to items:** every expert measures user–item compatibility, not only a vector contribution.
3. **Never fuse with missing evidence as if it were zero:** weights are renormalised over available experts.
4. **Train the router on held-out behaviour:** the gate must see out-of-fold scores, including genuine cold items.
5. **Popularity is explicit:** a prior with a controllable strength, not hidden inside normalised scores.
6. **Cheap per pair:** gating and scoring are cheap enough for full-catalog ranking.
7. **Falsifiable:** each design choice is testable by ablation.

### 7.2 Notation and Task Formulation

Let U be users, I items, and S\_u = (i\_1, …, i\_L) the chronologically ordered history of user u. The task is next-item prediction: rank all items for the next interaction of u. Training counts are n\_i (item) and n\_u (user), L\_u = |S\_u|, and x\_i is the item text. All counts come from the training set. d\_f is the fusion dimension.

### 7.3 Semantic Input

A frozen text encoder produces t\_i = Encoder(x\_i) offline. A small encoder (all-MiniLM-L6-v2, 384-d \[15\]) is kept for continuity. The main encoder is a stronger general-purpose embedding model (for example a BGE- or E5-class model, 768-d \[16\]), and an optional frozen LLM-based embedding tests whether the benefit scales with encoder quality. PCA whitening, fitted on **training-item embeddings only**, is applied, followed by a learned projection to d\_t ∈ {128, 256}, giving t̂\_i. A text-quality feature q\_i = log(1 + token count of x\_i), together with field-presence flags, lets the model reduce reliance on text when it is short or missing. Items without training interactions still receive t̂\_i.

### 7.4 Hierarchical Content-Shrinkage Item Representation

```
μ_i = T(t̂_i)                       content prediction of the behavioural embedding (2-layer MLP)
κ_i = softplus(a + b·q_i)           prior strength, larger when the text is informative
λ_i = n_i / (n_i + κ_i)             posterior weight of behavioural evidence; λ_i = 0 for cold items
ē_i = μ_i + λ_i · δ_i               δ_i is a free per-item residual, penalised by ρ·||δ_i||²
```

The penalty on δ is a Gaussian prior around the content prediction, so the formula is the posterior mean of a simple hierarchical model (Proposition 1, Section 7.20): an item with many interactions moves away from its content prior, and an item with none stays at it \[45\]. Two mechanisms make μ a competent stand-alone embedding: (i) **δ-dropout**, which sets δ\_i to 0 for a random warm item in the batch with probability p\_δ; and (ii) an optional **distillation loss** that pulls μ\_i toward the stop-gradient ē\_i of items with n\_i ≥ 5 \[23\]. The weight λ\_i is also passed to the gate as a reliability feature. A hard switch (use the ID embedding if n ≥ 1, otherwise content) is kept as an ablation.

### 7.5 Experts

- **Semantic expert S.** A light encoder over the whitened text of the history gives h\_u^S, and p\_u = norm(W\_S h\_u^S). Score s\_S = τ\_S · cos(p\_u, t̂\_i). Available for every item.
- **Sequential expert Q.** A sequence encoder reads ē of the history items, and the item vector is ē\_i. Score s\_Q = ⟨h\_u, ē\_i⟩ / √d\_f, with **no unit-norm constraint on the item side**, so the vector norm can carry popularity as in standard SASRec-type scoring \[2\]. The encoder is chosen among GRU \[6\], SASRec \[2\] and Mamba \[4\], \[5\] on validation under the same budget. Mamba is a comparator, not a premise: histories are short, so its linear-time advantage does not apply.
- **Collaborative expert C.** LightGCN \[7\] with self-loop-augmented adjacency Â = D^(−1/2) (A + I) D^(−1/2), 2 layers, user nodes from ID embeddings and **item nodes initialised from ē\_i**, so isolated items keep their content embedding. In every epoch the training edges are randomly partitioned into a **message set** (default 75%) that builds the graph and a **supervision set** (25%) that supplies the positives for the expert’s loss, so a supervised edge is never visible in the graph used to score it. At inference the full training graph is used. Score s\_C = ⟨g\_u, g\_i⟩ / √d\_f. Availability: m^C\_i = 1\[n\_i ≥ 1\].

### 7.6 Popularity Prior

```
b(i) = g(t̂_i) + ψ(log(1 + n_i))
```

ψ is monotone non-decreasing (non-negative weights on a ReLU basis). The content term g lets a cold item inherit the popularity typical of its category and brand. The prior sits outside the experts and is scaled by γ ∈ \[0, 1.5\] in the fused score.

### 7.7 Reliability Features

The gate receives explicit availability and reliability signals:

```
r(u,i) = [ log(1+n_i), log(1+n_u), log(1+L_u), 1[n_i = 0], q_i, λ_i,
           max-cos(t̂_i, text of history), ρ_S(bin_i), ρ_Q(bin_i), ρ_C(bin_i) ]
```

Here ρ\_k(bin) is the **out-of-fold reliability** of expert k: its mean reciprocal rank on out-of-fold targets in the count bin of item i, a lookup table filled during gate training (Section 7.9). It tells the gate how trustworthy expert k has actually been for items like this one.

### 7.8 Gate and Fused Score

```
A(i)     = {S, Q} ∪ ({C} if n_i ≥ 1)                          available experts
logit_k  = MLP_g([ r(u,i) || sg(s̃_k) || ψ_i || ψ_u ])_k      for k in A(i);  −∞ otherwise
g        = softmax(logit)                                    renormalised over available experts
s̃_k     = α_k(r) · s_k + β_k(r),  α_k > 0                  reliability-conditioned calibration
s(u,i)   = γ · b(i) + Σ_{k in A(i)} g_k(u,i) · s̃_k(u,i)
```

sg is stop-gradient, and ψ\_i = W\_ψ t̂\_i and ψ\_u = W’\_ψ h\_u are low-dimensional (for example 16-d) content summaries. Two gate variants are compared: **count-only** (only the count and availability features of r) and **content-aware** (full input), which tests whether the gate learns more than a function of popularity. An optional weight floor ε and an entropy term λ\_H prevent collapse. A representation-level alternative (summing weighted vectors and applying an MLP scorer) is kept as an ablation, because summing a user vector with item vectors gives the scorer no direct user–item matching term.

### 7.9 Training Procedure

**Objective.** Every expert is trained with a **full-softmax cross-entropy over all items** (10⁴–10⁵ items is affordable). Sampled objectives with non-uniform negatives bias scores unless corrected \[32\], and full cross-entropy is much stronger for SASRec-type models \[41\], \[42\]. A sampled loss with logQ correction is an ablation. Training runs up to 200 epochs with patience 10 on validation NDCG@20, using AdamW; the best epoch is reported.

**Three stages.**

```
Stage 1  Experts.  For the base split and for each item fold f = 1..K (K = 5, stratified by
         count quantile): train S, Q, C and the prior b on the data with fold-f items removed
         (no positives, no graph edges, delta_f frozen at 0; the items remain in histories as
         content-only tokens).  Losses: full-softmax CE per expert; delta-dropout p_delta;
         message/supervision edge split 75/25.

Stage 2  Gate.     Gate training set = validation LOO targets scored by the base experts
                                     + pseudo-cold targets: positives i in fold f scored by experts(f).
         Train the gate g, the calibrators (alpha_k, beta_k) and the prior weights on this set with
         full-softmax CE on the fused score. Fill the reliability tables rho_k(bin) from the same
         out-of-fold scores. Experts are frozen; an inner K-fold over validation users guards
         against gate overfitting.

Stage 3  Operating point.  Choose gamma* on validation with the rule in Section 7.10.

Refit    Optionally refit the experts on train + validation with the chosen epochs, keep the gate
         fixed, and evaluate once on test.
```

**Why item-blocked folds instead of random masking.** Masking an input leaves the item’s trained parameters in the model, so it never reproduces the true warm/cold score gap. Item-blocked folds do, because the experts have really never seen those items. Because the gate only ever sees out-of-fold expert scores, it cannot reward an expert merely for fitting its training data (Proposition 3, Section 7.20) \[43\], \[44\]. A known limitation of stacking is a mild shift between the fold experts and the final experts; ablation G5 (Section 7.16) measures it.

### 7.10 Operating-Point Rule

```
R       = strongest baseline on validation, chosen among ALL baselines, including popularity,
          the calibration and boosting baselines and the prior-augmented (“+P”) variants
For each gamma on a grid in [0, 1.5]:
    L_all(gamma)   = lower 95% bound (paired bootstrap over users) of
                     NDCG@10_all(gamma) / NDCG@10_all(R) - 1
    L_macro(gamma) = the same bound for the warm-macro NDCG@10
    Sparse(gamma)  = Recall@50 on the Sparse aggregate
gamma*  = argmax Sparse(gamma)   subject to   min(L_all(gamma), L_macro(gamma)) >= -delta
If no gamma is feasible, report “no feasible operating point”, which is a result.
```

The full γ-frontier (overall NDCG against Sparse recall, with intervals) is reported for every model, including baselines given the same prior. This separates the effect of fusion from the effect of the prior.

### 7.11 Inference Pipeline

1. Encode item text offline, whiten, and cache t̂\_i.
2. Compute ē\_i for every item (content prediction plus count-weighted residual).
3. Encode the user history with the sequence encoder and the semantic profile network; run the graph expert on the full training graph.
4. Score all candidates with the three experts (matrix products), compute the prior, the reliability features and the masked gate weights.
5. Form the fused score, exclude items in the user’s history, and return the top K.

Cost is three matrix products plus one small gate pass per candidate chunk. Parameters, training time per epoch, and GPU and CPU latency per user are reported (Section 7.14).

### 7.12 Baselines and Tuning

| Group | Models |
| :-- | :-- |
| Non-personalised | Popularity; recency-weighted popularity; **content-predicted popularity** (the prior b alone); **training-free semantic kNN** (mean history text embedding against item text) |
| ID sequential | GRU4Rec \[6\], SASRec with full cross-entropy \[2\], \[41\], BERT4Rec \[3\], \[42\], Mamba4Rec \[4\] |
| Graph | LightGCN \[7\], with the leakage audit of Section 9.2 |
| Text-based and hybrid sequential | UniSRec \[8\], VQ-Rec \[9\], Recformer \[10\]; TIGER \[11\] if feasible; SASRec with text, concatenation fusion and content-only models as ablative references |
| Long-tail sequential | CITIES \[25\], MELT \[26\], LLM-ESR \[27\], given the same frozen text embeddings |
| Cold-start | DropoutNet \[21\], Heater \[22\], ALDI \[23\], used as item-embedding generators inside the sequence model |
| Cold-item calibration baselines | A single additive offset c added to the scores of items with n = 0 (tuned on validation-cold items, never on test); separate z-scoring of warm and cold item scores; rank normalisation within item groups. Applied to the strongest content-based model, SASRec with text, the text-only model, UniSRec and the ALDI/Heater generators |
| Boosting and re-ranking baselines | Count penalty s′ = s − η·log(1 + n\_i) with η tuned on validation; inverse-popularity weighting at inference; calibrated re-ranking \[58\]. Applied to the strongest ID-sequential model and to SASRec with text |
| Fusion-family controls | F0–F16 of Section 7.13: the concatenation fusion (`concat_fusion`) and its variants, additive and gated-sum fusion, global and user-conditioned score weights, product of experts, cross-attention, stacking, reciprocal rank fusion and hard routing, all on the same three experts with matched parameters, budgets and seeds. The oracle router is an upper bound for regret |
| **Prior-augmented (“+P”) variants** | Every learned baseline also with the same prior b and its own γ search, so gains from the prior are not attributed to fusion |

**Why the calibration and boosting baselines matter.** In the preliminary study, Cold NDCG@10 was at chance in the full-catalog pool for almost every model. Part of that failure may be a warm/cold score gap rather than poor content matching, in which case a single offset would recover much of it. If it does, that share of the Cold gain is reported as a calibration effect, and AFHE-Rec must beat the calibrated baselines to claim more. The same holds for a hand-written count penalty against the learned fusion.

**Tuning and fairness.** Every model, baseline or proposed, receives the same number of trials (target 40, sequential model-based search \[55\]) over search spaces of the same size, up to 200 epochs with patience 10, selected on validation only. Final runs use **5 seeds** for every model. The strongest baseline for P1, P2 and P3 is chosen on validation among all baselines, including popularity, the calibration and boosting baselines and the “+P” variants. If a model is dropped for cost, it is dropped from every comparison.

### 7.13 Fusion-Family Study and Contribution Analysis

In the preliminary study, the concatenation fusion (the same three branches, concatenated representations, no gate) scored 0.0104 overall against 0.0020 for the gated model. The study cannot say whether the difference came from the fusion operator, the gate, the handling of missing evidence, the cold simulation, the auxiliary losses or training dynamics. A controlled study varies one factor at a time.

**(a) Fusion-family variants.** All variants use the same three experts and inputs, parameter budgets within ±10% (adjusting d\_f), the same loss, tuning budget and seeds, selection on validation only, the degeneracy check of Section 8.8, and the dominance matrix of Section 7.19(a). Variants differ along four axes: fusion **level** (early, mid, late), **weighting** (none, global, user, availability, reliability), **handling of missing evidence** (zero vector, mask, flags, dropout) and **training** (joint, staged, out-of-fold). Core members are marked ★.

| ID | Variant | Level | Weighting and missing evidence | Question |
| :-- | :-- | :-- | :-- | :-- |
| F0 ★ | **Concatenation fusion** (`concat_fusion`): concatenate S, Q, C representations, one MLP scorer | Mid | None; missing = zero vector | Reference point of the study |
| F1 | Concatenation on subsets {S, Q}, {S, C}, {Q, C} | Mid | None | Which expert pairs work without a gate? (part of the lattice) |
| F2 ★ | Additive fusion: mean of branch vectors, dot-product scorer | Mid | None | Does the extra capacity of concatenation matter? |
| F3 | Gated-sum vector fusion \[20\] | Mid | Learned vector gate without availability input | Value of gating at representation level |
| F4 ★ | Concatenation plus availability flags and log-counts as extra inputs | Mid | Information only, no gate | Is availability information alone enough? (H16) |
| F5 ★ | Score-level fixed global weights | Late | Global scalars, renormalised over available experts | Value of any adaptivity |
| F6 ★ | Score-level user-conditioned gate (AO0) | Late | User only | Value of user conditioning |
| F7 ★ | Score-level availability and count gate with masked renormalisation | Late | Availability, counts | Value of availability conditioning |
| F8 | Concatenation, then an availability gate on top | Mid + late | Both | Do the two mechanisms add up? |
| F9 | Concatenation with expert dropout, p ∈ {0.1, 0.3} | Mid | Dropout simulates missing evidence | Does robustness training replace the gate? |
| F10 | Cross-attention fusion: item queries attend over the user’s expert tokens \[S, Q, C\] | Mid | Learned attention; missing token masked | Does richer interaction help? |
| F11 | Factorisation-machine or bilinear interaction fusion over branch vectors \[68\] | Mid | Pairwise interactions | Do pairwise interactions matter? |
| F12 | Product of experts: weighted sum of calibrated log-probabilities \[67\] | Late | Calibrated; availability mask | Logit-space versus mixture-space combination |
| F13 ★ | **Stacking:** a second-stage ranker (small MLP or gradient-boosted trees \[70\]) on out-of-fold expert scores and reliability features | Late | Learned, out-of-fold | A strong, simple late-fusion alternative to the gate |
| F14 ★ | **Reciprocal rank fusion** of the experts’ ranked lists \[65\] | Late | Rank-based, training-free | Is learning needed at all? |
| F15 | Hard top-1 routing (sparse mixture of experts) | Late | Availability, user | Is soft mixing better than selection? |
| F16 | Early fusion only: text added to the sequence input, no semantic expert (`sasrec_text`) | Early | None | Where should text enter? |

A 2 × 2 design crosses {global weights, learned gate} with {in-sample training, out-of-fold training} to test H15. It shows whether the gate helps only when it is trained on out-of-fold scores.

**(b) Expert-subset lattice and Shapley attribution.** All seven non-empty subsets of {S, Q, C} are evaluated under concatenation fusion and under the gated fusion. Let v(A) be the metric of subset A (Recall@50 on Sparse, NDCG@10 per segment), and v(∅) the prior-only or popularity baseline. The **Shapley value** of each expert \[66\] and the pairwise **synergy** v(i,j) − v(i) − v(j) + v(∅) are reported per segment. Negative synergy indicates redundancy and positive synergy complementarity. The attribution also shows the effect of the graph expert inside each fusion family, which tests the preliminary observation that the graph hurt the gated model but not concatenation (H17).

**(c) How the outcomes are read.**

| Outcome | Reading | Action |
| :-- | :-- | :-- |
| Concatenation-family variants (F0, F4) match or beat the gated variants | Gating adds nothing beyond information and capacity | Report H6 and H16 as negative; the contribution rests on I1, I3, I4 and the diagnostics |
| F4 ≈ F7 | The active ingredient is availability information, not the gate | Simplify the architecture |
| F13 or F14 is best | Late fusion is enough | Compare gate and stacking under out-of-fold training; consider stacking as the main model |
| Gate beats global weights only with out-of-fold training | Out-of-fold training (I1) is the active ingredient (H15) | Emphasise I1 |
| The graph’s Shapley value is negative in some families | The graph is harmful under that fusion | Revisit I5 and diagnostic D8 |

### 7.14 Evaluation Metrics

Each metric is chosen for the claim it tests. The preliminary study showed that one top-10 metric cannot serve both goals of the title: it has almost no resolving power on sparse items, and on the overall average it mostly measures the Head.

| Claim | Metrics | Role |
| :-- | :-- | :-- |
| Sparse items are ranked better | **Sparse Recall@50** (primary); Recall@20 and @100; NDCG@20; mean percentile rank (MPR); mean log-rank | P1 primary; others secondary |
| Cold items can compete | **Cold-only-pool Recall@20** (primary); cold-only-pool MPR; **cold-to-warm ranking probability (CWP)**; chance level | P2 primary; others secondary |
| Overall accuracy is preserved | **Overall NDCG@10** and **warm-macro NDCG@10** (primary); Recall@K; Head and Mid NDCG@10 as guardrails | P3 |
| The gain is not spurious | Hit share by segment; sparse precision; sparse hits per 10,000 users; coverage; Gini; ARP | Secondary; always read beside accuracy |
| Probabilistic quality | Target log-likelihood under the full softmax, by segment | Secondary |
| Relevance beyond the logged target | Unique-hit rate and overlap between models; soft-hit lift; popularity-stratified and SNIPS recall; future-window recall; judged relevance of recommended-but-unlogged items | Secondary (Section 7.19); H11–H13 |
| Trade-off interpretation | Pareto-dominance matrix and frontier over (overall or warm-macro NDCG@10, Sparse Recall@50); distance to the frontier | Decides how a score drop is read (Section 7.19a); H10 |
| The gate is useful | Routing regret; agreement AUC; knock-out faithfulness | P4 and Section 7.18 |
| Cost | Parameters, training time, latency, memory | Secondary |

**Definitions.**

- **Recall@K** equals HR@K with one target per user, so only Recall@K is reported. NDCG@K is the usual discounted gain.
- **Mean percentile rank (MPR)** is the mean of rank / pool size over targets (lower is better). It stays informative when almost no target reaches the top 10. The mean log-rank is reported alongside because it weights improvements near the top more.
- **Cold-to-warm ranking probability (CWP).** For a cold target, the share of warm candidates (excluding the user’s history) that it outranks, averaged over cold targets. A value of 0.5 is chance. It shows whether a warm/cold calibration gap exists regardless of any top-K cut-off.
- **Warm-macro NDCG@10.** The equal-weight mean of NDCG@10 over Head, Mid, Tail and Few-shot, so the Head cannot dominate. Cold is reported separately because it sits near chance in the full-catalog pool.
- **Sparse precision.** Among the Sparse items that appear in the top-10 lists, the share that are hits. Together with **sparse hits per 10,000 users**, it expresses gains as a count that is easy to read.
- **Target log-likelihood.** The mean log-probability of the target under the full softmax of the fused score, after one temperature fitted on validation. It is continuous, so it still moves when top-10 hits are near zero.
- **Popularity-stratified recall** \[64\] (recall with targets weighted inversely to popularity) is a descriptive cross-check of the segment results.
- **Curves over K** (K = 5, 10, 20, 50, 100) are reported for Recall and NDCG. They are descriptive and the primary cut-offs do not change.
- **Informativeness.** Chance levels are printed beside every segment table. A comparison in which all models are within about three times chance is labelled uninformative and is not interpreted.
- **Exposure** (ARP, coverage, Gini, exposure share) is read only beside accuracy, because a weak model can show high coverage by spreading a poor list over the tail (coverage 0.89 with NDCG@10 of 0.002 in the preliminary study) \[29\].
- **Efficiency:** parameters, training time per epoch, GPU and CPU latency per user under full ranking, memory.
- All ranking metrics use the full catalog, with no sampled negatives \[36\].

### 7.15 Statistical Analysis Plan

- **Seeds.** At least 5 seeds per model; per-user metrics are averaged over seeds.
- **Uncertainty.** A two-level bootstrap (resample users within seeds, then seeds; 10,000 resamples) \[52\]. Segment endpoints also use an **item-clustered** resample, because targets on the same item are not independent and some segments have few items. Seed standard deviation is reported alongside.
- **Margin δ.** Fixed before the confirmatory run, from a noise-floor study and a power analysis (Section 9.2): the smallest value, at least 3% relative, at which the non-inferiority test has 80% power when the true difference is zero. Non-inferiority is shown if the lower confidence bound of the relative difference exceeds −δ \[51\].
- **Multiplicity.** Holm correction across the superiority endpoints P1, P2 and P4 within each dataset \[53\]. P3 is an intersection–union test: non-inferiority must hold for both overall NDCG@10 and warm-macro NDCG@10, each at the same one-sided level, so no further adjustment is needed. The margin δ and the segment-specific margins of the Head and Mid guardrails come from the power analysis; a guardrail without enough power is reported descriptively and not as a test. H10 is tested as an intersection–union (non-dominance on both axes). The exploratory family (H11–H22, ablations, fusion-family and accuracy-track comparisons) uses Benjamini–Hochberg false-discovery control \[54\].
- **Reporting.** Every comparison gives an effect size and a confidence interval, plus win/tie/loss counts across seeds and datasets. Automated checks require minima (at least 5 seeds, at least 30 tuning trials, margin greater than twice the seed standard deviation) instead of equality.

### 7.16 Ablation Program

The ablation program is organised in three tables. Core ablations (★) run on every dataset with 5 seeds, and the others run on dataset A. The accuracy-only reference family is in Section 8, the fusion-family study in Section 7.13, and behaviour analyses in Section 7.18.

**Gate and fusion components**

| ID | Variant | Question |
| :-- | :-- | :-- |
| G1 ★ | Unmasked softmax gate | Does renormalising over available experts matter? (H3) |
| G2 ★ | Count-only learned gate | Does the gate learn more than popularity? (H6) |
| G3 ★ | Rule gate g = σ(a − b·log(1+n)) with the prior | Is a two-parameter rule enough? (H6) |
| G4 ★ | Fixed global weights | Value of adaptivity |
| G5 ★ | Gate trained on in-sample scores of the final experts | Value of cross-fitting (H4) |
| G6 | Gate with random input masking | Item-blocked folds versus masking (H4) |
| G7 | No reliability tables ρ\_k | Value of measured reliability |
| G8 | No calibration (α\_k, β\_k) | Value of calibrated scores |
| G9 ★ | Oracle router | Upper bound and regret reference (H7) |
| G10 | Category-blocked versus random item folds | Does the gate generalise to unseen product types? (H4) |

**Representation and experts**

| ID | Variant | Question |
| :-- | :-- | :-- |
| R1 ★ | ID-only item embedding | Value of content in the representation (H5) |
| R2 ★ | Hard switch (ID if n ≥ 1) | Value of shrinkage (H5) |
| R3 | Fixed κ versus learned κ(text) | Value of text-conditioned prior strength (H5) |
| R4 | No δ-dropout, no distillation | Needed for a competent μ? |
| R5 | Cold items in histories: content embedding / dropped / unknown token | Is the default treatment sound? |
| E1–E4 ★ | Remove S, Q, C or P | Marginal value of each expert (H2) |
| E5 ★ | Standard LightGCN (visible supervised edges) versus the leak-free expert | Isolates the leakage fix (H2) |
| E6 | Message fraction 0.6 / 0.75 / 0.9; layers 1 / 2 / 3 | Sensitivity of the collaborative expert |

**Objective, encoder, text and prior**

| ID | Variant | Question |
| :-- | :-- | :-- |
| L1 | Sampled versus full versus sampled + logQ | Effect of the loss on Head and Tail |
| X1 ★ | GRU / SASRec / Mamba encoder | Dependence on the sequence encoder (H1) |
| X2 ★ | MiniLM / BGE- or E5-class / LLM embedding | Does text quality scale the benefit? (H1) |
| X3 | Whitening on or off; d\_t, d\_f | Projection fidelity |
| X4 | Text fields: title only; + brand; + category path; full template; full without category path or brand (items without a description reported separately) | Which text fields carry the signal? |
| Pr1 ★ | γ-frontier for all models, with and without the prior | Fusion effect separated from prior effect |
| Pr2 | Prior without the content term | Does the content-predicted prior help cold items? |
| V1 | Representation-level fusion | Score-level versus representation-level fusion |

### 7.17 Accuracy-Only Reference Family

The accuracy-only reference family (AO0–AO29) is defined in Section 8, together with the accuracy-only evaluation of all other models. It is kept outside the main experimental design because it deliberately switches off cold-start simulation and all sparse-item machinery, so that the question “which models win when only accuracy and precision matter?” can be answered on its own terms.

### 7.18 Behaviour Analyses

These analyses test how the model behaves rather than only whether it wins. Items marked *core* belong to the core tier (Section 4.4), the others are extended, and all are exploratory unless stated.

**(a) Gate analysis (core).**

1. **Mean weights per segment** and weights as a function of log(1+n), with bootstrap bands. Normalised entropy and between-segment effect sizes serve as a collapse check.
2. **Routing regret.** For each test case, determine which expert alone ranks the target best. The oracle router picks that expert. Regret is the NDCG gap between the gate (or the rule, or fixed weights) and the oracle router. It separates poor routing from poor experts (H7, P4).
3. **Agreement.** AUC of g\_k for the event “expert k ranks the target best”, against chance and against the rule gate.
4. **Knock-out faithfulness.** At test time, remove expert k and measure the NDCG change per segment. A faithful gate shows a larger drop where g\_k is larger.
5. **Text-degradation test.** Truncate or blank item text for a random subset and check that g\_S falls, and that the loss is smaller for items where the gate lowered g\_S.
6. **Case studies.** About ten cold and few-shot items per dataset with their text, the user’s recent history, the rank under each expert, the gate weights and the final rank.

**(b) Item warm-up curves (core).** Items are binned by training count n ∈ {0, 1, 2, 3, 4, 5, 6–10, 11–20, 21–50, >50}. For each bin the report gives NDCG@10 and mean percentile rank (with item-clustered bands) for the ID-only sequential model, the content-only model, each expert alone, the full AFHE-Rec and the strongest baseline. Three quantities are derived: the empirical **crossover count n\*** at which the ID-only model first beats the content-only model; the learned **shrinkage midpoint** κ̄ (the n at which λ = 0.5, that is n = κ); and the mean gate weight on the semantic expert as a function of n. Because observational bins confound item age and popularity with count, a **controlled warm-up experiment** (extended) keeps only the first m training interactions (m = 0, 1, 2, 3, 5, 10) of a random subset of warm items, retrains, and evaluates the same items on their later targets.

**(c) History-length strata (core).** Test users are binned by L\_u (cut points frozen from training quantiles, for example 2–3, 4–5, 6–8, 9–15, >15). For each bin and each item segment the report gives NDCG@10 for all models and the gate weights. With mean histories of about 8, this shows when the sequential expert helps and when the semantic expert carries the ranking.

**(d) Substitute versus complement analysis (extended).** Similar text can mean a substitute (a second keyboard) when the user needs a complement (a keyboard cover). The report gives (i) the share of top-K items in the same leaf category as the user’s last item, against the same share for the observed targets, (ii) NDCG@10 on targets labelled complement, substitute or unrelated where the metadata offers such labels (for example a bought-together field, in the spirit of \[62\]), used **only to label this analysis and never as model input**, and (iii) about ten case studies. These fields derive from behaviour, so the labels are approximate.

**(e) Error taxonomy (core).** Each Sparse miss is assigned to one class: (1) the target ranks beyond 1,000 under every expert (no expert sees it); (2) one expert ranks it well but fusion loses it (a routing failure); (3) the item has missing or short text; (4) a cold item outranked by warm items (low CWP); (5) the target is in the same leaf category as the user’s last item, or not. The class shares per model show what to improve. Most misses in classes (1) and (3) mean the experts or the text are the bottleneck, so the text encoder and shrinkage should be improved before the gate. Most in class (2) mean routing is the bottleneck, so the gate, the reliability features and the calibration should be improved.

**(f) Pre-specified secondary expectations (exploratory).**

| ID | Expectation | Test |
| :-- | :-- | :-- |
| SE1 | The learned shrinkage midpoint κ̄ lies within the interval of the empirical crossover n\* | Interval overlap, per dataset |
| SE2 | The cold-item offset baseline recovers part of the Cold gap in the full-catalog pool but much less in the cold-only pool | Paired differences with item-clustered intervals |
| SE3 | The semantic expert is relatively stronger on short histories and on substitutes; the sequential and collaborative experts on long histories and complements | Interaction of expert and stratum |
| SE4 | Category-blocked cross-fitting is at least as good as random-block cross-fitting on a separate new-category stratum of test items whose categories were held out | Paired difference |

### 7.19 Relevance Beyond the Single Logged Target, and Frontier Analysis

Standard evaluation credits one logged next item. Three consequences follow. A relevant item that was not logged counts as a miss (unobserved does not mean irrelevant \[35\]). Logged interactions are skewed toward exposed, popular items, so the metric is biased against tail recommendations (Proposition 4, Section 7.20). And a lower overall score cannot be read as a sign of better sparse-item behaviour without evidence. The analyses below address these points. They are proxies and are reported beside the primary endpoints, never instead of them.

**(a) Pareto dominance and frontier analysis (core).** Each model and variant is plotted as a point (overall or warm-macro NDCG@10, Sparse Recall@50) with confidence regions, and gated models appear as a γ-frontier. A model is *Pareto-dominated* if another model is at least as good on both axes and strictly better on one (paired intervals). Rule: a drop in overall accuracy is interpreted as a trade-off **only if Sparse quality rises**; a dominated model is a failure, not a balance. A dominance matrix (all models against all models) and the distance of each model to the frontier are reported. In the preliminary study the gated prototype was dominated by the concatenation fusion, the text-only model and the no-graph variant on both axes (H10).

**(b) Complementarity and unique hits (core).** For models m₁ and m₂ and for Sparse targets, let hits(m) be the set of (user, target) pairs with the target in the top-K (K = 10 and 50). The report gives the **unique-hit rate** |hits(m₁) \\ hits(m₂)| / |targets|, the overlap (Jaccard) of the hit sets, and the recall of the union. Inside AFHE-Rec it gives the sparse hits found only by S, only by Q, only by C, and by none (the oracle-union ceiling). Complementarity above zero means fusion has room to help, and AFHE-Rec is expected to retrieve sparse hits that the strongest baseline does not, at equal list length (H12).

**(c) Popularity-debiased evaluation (core).** Popularity-stratified recall \[64\] and self-normalised inverse-propensity recall \[31\] with propensities p\_i ∝ n\_i^ρ, ρ ∈ {0.5, 1}. These depend on an assumed exposure model, so they are sensitivity analyses: if a conclusion flips under plausible ρ, that is reported (H11).

**(d) Soft hits (extended).** The neighbourhood of a target contains items of the same product group (for example the same parent product) or the same leaf category with text cosine above a threshold τ fixed on validation. A *soft hit@K* occurs if any top-K item (excluding the user’s history) lies in the neighbourhood. The **soft-hit lift** is soft hit divided by exact hit, per segment. If a user’s next item is one mouse model and the model recommends another mouse model in the same category, the soft hit counts the near-miss. It rewards similarity and cannot show that the alternative was better, so it is used to test H13 and not as an endpoint.

**(e) Future-window evaluation (extended).** The targets are all distinct items the user interacts with in the next W interactions (W = 5) or the next 30 days, and Recall@K uses set targets. This reduces the penalty for alternatives bought shortly after the logged item.

**(f) Judged relevance on a sample (extended).** For each model, 200 recommended-but-unlogged sparse items are judged for acceptability given the user’s history, by independent human raters or by a language-model judge validated against a human subset \[69\]. The report gives judged precision and the rate of relevant-but-unlogged items. The sample is small and judges are biased, so the result is descriptive. Online testing is out of scope.

**(g) Decision rule for the “relevant alternative” claim.** The claim that a lower exact-hit score reflects relevant alternatives is accepted only if (i) the model is not Pareto-dominated on exact hits, (ii) its soft-hit lift is higher than the baseline’s, and (iii) the judged relevance of its recommended-but-unlogged items is higher. Otherwise it is reported as unsupported.

### 7.20 Analytical Properties

Four short results explain why the design choices are expected to help. They are given as propositions with proof sketches, and formal statements with all assumptions go to the thesis appendix. They motivate the design and do not replace the experiments.

**Proposition 1 (shrinkage is a posterior mean).** Suppose the behavioural embedding of item i satisfies e\_i \~ N(μ\_i, τ²I), and that its n\_i interactions give an unbiased estimate ê\_i with noise variance σ²/n\_i per coordinate. The posterior mean is μ\_i + λ\_i(ê\_i − μ\_i) with λ\_i = n\_i / (n\_i + κ) and κ = σ²/τ², and the posterior variance is τ²(1 − λ\_i). The representation ē\_i = μ\_i + λ\_i δ\_i of Section 7.4 has this form with δ\_i = ê\_i − μ\_i. For a cold item (n = 0), λ = 0 and the representation reduces to the content prediction; as n grows it tends to the behavioural estimate \[45\]. The quantity 1 − λ\_i is a natural uncertainty feature for the gate. The Gaussian assumptions are an inductive bias, not a claim, and ablation R3 tests learned against fixed κ.

**Proposition 2 (unmasked fusion rescales the evidence that is available).** If an unavailable expert j is given a score of 0 and a gate weight g\_j, the fused score is Σ\_{k≠j} g\_k s\_k = (1 − g\_j) · s̄, where s̄ is the score that a gate renormalised over the available experts would give. The available evidence is therefore multiplied by (1 − g\_j) and pulled toward 0. In the preliminary study the mean weight on the masked collaborative branch for cold items was 0.264, a 26% shrinkage that has nothing to do with relevance. Whether this lowers or raises an item’s rank depends on the sign of the scores, which is why the calibration (α\_k, β\_k) aligns zero points as well. Masked renormalisation removes the distortion by construction (Σ\_{k∈A(i)} g\_k = 1).

**Proposition 3 (in-sample gate training is optimistic about high-capacity experts).** For a model with p effective parameters fitted to N examples by maximum likelihood, the expected in-sample log-likelihood exceeds the expected out-of-sample one by about p/N per example \[63\]. Experts with one free embedding per user and item (ID sequence models and graph experts) have the largest optimism. A gate trained on in-sample scores selects experts by training fit, so it over-weights them, which is the failure suspected for the graph branch. Out-of-fold scores estimate out-of-sample performance, which removes this bias in expectation \[43\], \[44\]. Item-blocked folds extend the argument to items the experts have never seen, which is the situation of cold items at test time.

**Proposition 4 (the logged-hit metric is exposure-biased).** Suppose a user finds item i relevant with probability r\_i, the platform exposes it with probability e\_i, and an interaction is logged only if both occur. The expected credit for recommending i is proportional to e\_i·r\_i. Two items of equal relevance but exposures e\_tail ≪ e\_head receive expected credit in the ratio e\_tail / e\_head, so a ranker that orders by true relevance scores below one that orders by e\_i·r\_i, and the loss is largest for low-exposure items. Inverse-propensity weighting divides by e\_i and restores r\_i in expectation, but the variance grows as e\_i shrinks \[31\]. The statement concerns measurement. It does not show that any particular model is better.

### 7.21 Cross-Dataset Synthesis and Equivalence Analysis

- **Meta-analytic summary (extended).** The per-dataset relative differences for P1 and P3 are pooled with fixed-effect and random-effect (DerSimonian–Laird \[59\]) models, with heterogeneity measured by I² \[60\] and a leave-one-dataset-out check. With only three datasets the between-dataset variance is poorly estimated, so the pooled estimates are descriptive and do not replace the per-dataset tests.
- **Equivalence view.** In addition to the one-sided non-inferiority test (P3), the relative difference in overall NDCG@10 is compared with a **region of practical equivalence** (−δ, +δ) \[61\]. The report gives the share of bootstrap draws that fall inside the region, below it and above it. Equivalence is claimed only if the 95% interval lies inside the region. This is a different question from non-inferiority (“is AFHE-Rec not worse?” versus “is it practically the same?”), so both are shown.
- Win/tie/loss counts across seeds and datasets accompany both views.

---

## 8. Accuracy-Only Evaluation Track

### 8.1 Purpose and Questions

The main study judges models on sparse and cold items and treats overall accuracy as a constraint. This section defines a separate track that asks the complementary question: **if cold start and sparse-item goals are removed and only accuracy and precision matter, which models beat which others, and by how much?** The track is evaluated for **all models**, not only for AFHE-Rec. It serves five purposes:

1. **An honest accuracy ranking** of every baseline, fusion variant and AFHE variant under identical conditions.
2. **Implementation checks** against published results and popularity parity (diagnostics D0 and D1) in the setting where such results exist.
3. **Finding what raises accuracy** (features, capacity, loss, augmentation, ensembling) so that it can be carried into the full model.
4. **Measuring the price of the sparse-item mechanisms:** the accuracy of the full AFHE-Rec against the best accuracy-only model.
5. **Separating fusion effects from cold-start effects:** a fusion that wins here but not in the main study (or the reverse) shows which of the two it serves.

The track answers RQ15–RQ17 and tests H19–H23 (Sections 5.2 and 5.3). It makes **no claim about sparse or cold items**, and its tuned models are never substituted for the primary model of the main study (Section 8.8).

### 8.2 Protocol: What Is Switched Off

| Aspect | Accuracy-only track | Main study |
| :-- | :-- | :-- |
| Cold simulation | **None.** No held-out cold items, no simulated cold start (p\_cold = 0), no history masking (p\_hist = 0), no organic new-item split | Random and organic cold items (S1, S2) |
| Splits | **S0:** standard per-user chronological leave-one-out on the final 5-core data, all items kept in the catalog. S3 (global temporal split) as a sensitivity check | S1–S3 |
| Candidates | Full catalog, with the user’s history excluded (DA6 allows repeated items) | Same |
| Data | Datasets A, B and R (and C if available). Items that happen to have no training interaction are kept and reported separately; they are not used for any claim about cold start | A, B, C, R |
| Model selection | Validation NDCG@10 on all validation targets (tie-break Recall@20); loss and negatives tuned per model | Sparse and accuracy endpoints |
| Features | Whatever the model class uses (IDs, text, attributes, time intervals). **No item-count, availability or cold-start features, no stratified negatives, and no popularity prior** unless a variant adds one on purpose | Includes availability, counts and the prior |
| Budget and seeds | Same as the main study: 40 trials, up to 200 epochs, patience 10, 5 seeds | Same |
| Claims | Accuracy and precision only | Sparse quality with an accuracy constraint |

### 8.3 Models Compared

All models are tuned for accuracy under the protocol above, with the same trial budget and seeds.

| Group | Models | Notes |
| :-- | :-- | :-- |
| Non-personalised | Popularity; recency-weighted popularity; training-free semantic kNN | Lower reference |
| ID sequential | GRU4Rec with the improved losses of \[56\], SASRec with full cross-entropy \[2\], \[41\], BERT4Rec \[3\], \[42\], Mamba4Rec \[4\] | Parameter budgets matched within ±10% |
| Feature-aware sequential | SASRec with text; SASRec with category and brand attributes (FDSA-style \[76\]); time-interval-aware self-attention (TiSASRec \[74\]); self-supervised variants (CL4SRec \[73\], S3-Rec \[75\]) | Tests which side information raises accuracy |
| Graph | LightGCN \[7\] | Leak-audited (Section 9.2) |
| Text-based and hybrid | UniSRec \[8\], VQ-Rec \[9\], Recformer \[10\], TIGER \[11\] if feasible; text-only model |  |
| Long-tail sequential | CITIES \[25\], MELT \[26\], LLM-ESR \[27\] | Evaluated for accuracy only |
| Fusion family | F0–F16 of Section 7.13, tuned for accuracy | Concatenation, additive, gated, stacking, rank fusion and others |
| AFHE accuracy-only family | AO0–AO29 (Section 8.7) | The three-expert architecture with sparse-item machinery off |
| Full AFHE-Rec | At γ\* and at the accuracy-optimal γ | Measures the price of the sparse-item mechanisms |
| Ensembles | Seed ensemble; top-m score averaging; stacking of the top models (EN1–EN5, Section 8.6) | Measures headroom above any single model |

Cold-start generators (DropoutNet, Heater, ALDI, CLCRec) are excluded because the track has no cold items by design.

### 8.4 Accuracy and Precision Metrics

- **Primary:** NDCG@10. **Co-primary:** Recall@20 (hit rate). Also NDCG@5 and @20, Recall@5, @10 and @50, and MRR.
- **Precision.** With one target per user, Precision@K equals Recall@K divided by K and carries no new information. Precision is therefore measured under the **future-window protocol**: the targets are the distinct items the user interacts with in the next W = 5 interactions (or the next 30 days), and the report gives Precision@K, Recall@K, MAP@K and NDCG@K for K = 5, 10 and 20 with set targets. Model selection stays on leave-one-out validation NDCG@10.
- **Rank-based:** mean percentile rank (AUC = 1 − MPR) and target log-likelihood after one validation-fitted temperature.
- **Always reported as diagnostics:** non-Head NDCG@10, catalog coverage, ARP and Head share (the collapse check of Section 8.8), popularity-stratified recall \[64\], per-segment NDCG@10 (descriptive only), and efficiency (parameters, training time, latency).
- The popularity baseline and chance level are printed in every table.

### 8.5 Who Beats Whom: Comparison Method

- **Uncertainty.** As in Section 7.15: at least 5 seeds, two-level bootstrap, item-clustered resampling for segment diagnostics.
- **Win matrix.** For every ordered pair of models, the paired difference in NDCG@10 (and in the co-primary metrics) with Holm-adjusted significance within each dataset, and effect sizes. The matrix shows directly which model beats which.
- **Tournament summary.** Copeland score (significant wins minus significant losses), **Bradley–Terry strengths** \[72\] estimated from seed-level pairwise comparisons with bootstrap intervals, and mean rank across datasets and metrics (NDCG@10, Recall@20, MRR, Precision@10).
- **Top tier.** The set of models not significantly different from the best (paired, Holm-adjusted) is reported as statistically tied, so that a tiny lead is not over-read.
- **Multi-dataset ranking.** Friedman test with Nemenyi post-hoc and a critical-difference diagram across datasets and metrics \[71\]. With only three or four datasets this is descriptive.
- **Rank stability.** Kendall τ between the rankings on different datasets and between seeds (H22).
- **Accuracy–cost frontier.** Accuracy against parameters, training time and latency, with the Pareto set.
- **Ensemble headroom.** The gap between the best single model and the best ensemble (H21).

### 8.6 Accuracy-Track Ablations (all models)

These ablations are separate from the ablation program of Section 7.16, which serves the sparse-item claims. They ask what raises accuracy and precision, and they apply to every model class where the component exists. Core ablations (★) run on datasets A and B with 5 seeds, and the others on dataset A. All belong to the exploratory family (Benjamini–Hochberg, Section 7.15), and each is reported with the degeneracy check of Section 8.8.

**Inputs and features**

| ID | Variant | Question |
| :-- | :-- | :-- |
| IN1 ★ | ID-only versus + text versus + attributes (category, brand) versus + time intervals versus all, on SASRec and GRU4Rec backbones | Which side information raises accuracy? (H19) |
| IN2 ★ | Text encoder: MiniLM / BGE- or E5-class / LLM embedding; whitening on or off | Does text quality matter for accuracy? (H19) |
| IN3 | Attributes as learned embeddings versus as text only | Best way to use categorical side information |
| IN4 | Position encoding: learned / sinusoidal / none; time-interval embeddings \[74\] | Value of order and time information |
| IN5 | Text template: title only / + brand / + category path / full | Which text fields help accuracy? |

**Architecture and capacity**

| ID | Variant | Question |
| :-- | :-- | :-- |
| AR1 ★ | Layers, heads, d\_f, dropout (per model) | Is each model over- or under-parameterised for this data size? |
| AR2 ★ | Maximum history length {10, 20, 50} | Value of long histories when the mean length is about 8 |
| AR3 | Encoder type at matched parameters: GRU / SASRec / BERT4Rec / Mamba | Which sequence encoder wins on accuracy? |
| AR4 | Weight tying of input and output item embeddings | Effect on accuracy and head/tail behaviour |
| AR5 | Normalisation and activation (pre- or post-LayerNorm; GELU or ReLU) | Sensitivity to design details |
| AR6 | LightGCN: layers {0, 1, 2, 3}, edge dropout, standard versus disjoint message/supervision edges | Does propagation help, and does the leak fix matter for accuracy? |

**Objective and optimisation**

| ID | Variant | Question |
| :-- | :-- | :-- |
| OB1 ★ | Loss: full cross-entropy / sampled + logQ / BPR / BCE / label smoothing | Effect on accuracy (reproduces the finding of \[41\]) |
| OB2 | Negatives: uniform / popularity-based / in-batch / hard; number of negatives | Effect of the sampling scheme |
| OB3 ★ | Training length and schedule: 15 / 50 / 200 epochs; patience 3 / 10; warm-up and decay | Were the preliminary results under-trained? |
| OB4 | Weight decay, dropout types, embedding dropout | Regularisation effect |
| OB5 | Batch size and learning rate | Optimisation sensitivity |
| OB6 ★ | Selection metric: NDCG@10 / Recall@20 / MRR | Does the selection metric change the winner? |

**Data and augmentation**

| ID | Variant | Question |
| :-- | :-- | :-- |
| DA1 | Sequence augmentation: crop, mask, reorder, substitute \[73\] | Does augmentation help with short histories? |
| DA2 | Self-supervised auxiliary loss (contrastive or mutual information) \[73\], \[75\] | Value of extra supervision |
| DA3 | Training prefixes: all prefixes / last item only / sliding windows | How much of each sequence should be used? |
| DA4 ★ | Training fraction of users 25% / 50% / 100% (learning curves) | Which models scale with data? (links H14) |
| DA5 | Refit on train + validation versus train only | Effect of the final refit |
| DA6 | Repeated items excluded versus allowed in the candidates | Effect of reconsumption on accuracy |

**Ensembling and post-processing**

| ID | Variant | Question |
| :-- | :-- | :-- |
| EN1 ★ | Seed ensemble: average scores over the 5 seeds | Gain from variance reduction alone |
| EN2 ★ | Top-m score averaging across different models, weights chosen on validation | Headroom from model diversity (H21) |
| EN3 ★ | Stacking: a second-stage ranker on out-of-fold scores of the top models \[43\], \[70\] | Best learned combination of models |
| EN4 | Rank fusion of the top models \[65\] | Is a training-free combination enough? |
| EN5 | Distilling the ensemble into one model | Can a single model keep the ensemble gain? |
| PP1 | Temperature scaling on validation | Effect on log-likelihood and ranking |
| PP2 ★ | Popularity prior γ tuned for accuracy, added to every model (“+P”) | How much accuracy is explained by popularity? |
| PP3 | Score normalisation before averaging: z-score / rank / softmax | Sensitivity of ensembling to scale |

### 8.7 AFHE Accuracy-Only Family (AO0–AO29)

This family applies the accuracy-only protocol to the three-expert architecture itself. **How accurate is the architecture as a plain recommender when all sparse-item machinery is switched off?** Comparing it with the full AFHE-Rec gives the price (or gain) in overall accuracy of the sparse-item mechanisms (H23). The family is a **reference**, not a proposed model.

**Common settings** (L, M, G in the configuration names correspond to the semantic, sequential and collaborative experts S, Q, C):

- Gate conditioned on the user only: no item-count, availability or cold-start features.
- Full-softmax cross-entropy; no stratified or non-uniform negatives.
- No simulated cold start (p\_cold = 0) and no history masking (p\_hist = 0).
- No entropy regularisation, no item-blocked cross-fitting (I1), no reliability features (I2) and no popularity prior (γ = 0), except where a variant adds one on purpose.
- Tuned on **warm validation NDCG@10 only**, with the same trial budget and seeds as every other model.

```yaml
# Accuracy-only reference family (names follow the preliminary study; L=S, M=Q, G=C)
ao0_afhe_acc:       {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0}}
ao1_acc_no_text:    {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0, model.branches: [M, G], model.seq_input: id}}
ao2_acc_no_graph:   {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0, model.branches: [L, M]}}
ao3_acc_equal_gate: {family: acc, set: {model.gate: equal, train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0}}
ao4_acc_no_seq:     {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0, model.branches: [L, G]}}
ao5_acc_leakfree_g: {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0, model.graph: disjoint_edges}}
ao6_acc_prior:      {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0, model.prior: on, model.gamma: tuned_on_accuracy}}
ao7_acc_shrinkage:  {family: acc, set: {model.gate: user,  train.loss: full, train.p_cold: 0.0, train.p_hist: 0.0, train.lambda_entropy: 0.0, model.item_repr: shrinkage}}
```

**Variants that change which experts and components are present**

| ID | Variant | Experts / gate | Question |
| :-- | :-- | :-- | :-- |
| AO0 | Accuracy-only full model | S, Q, C; user gate | How accurate is the full architecture as a plain recommender? |
| AO1 | No text | Q (ID-only input), C; user gate | Does semantic evidence contribute to overall accuracy? |
| AO2 | No graph | S, Q; user gate | Does the collaborative expert contribute to overall accuracy? |
| AO3 | Equal gate | S, Q, C; equal weights | Does a learned user gate beat equal weights on accuracy? |
| AO4 | No sequence expert | S, C; user gate | Does the sequential expert contribute to overall accuracy? |
| AO5 | Leak-free graph | AO0 with the disjoint message/supervision expert (I5) | Does the leakage fix restore the value of the collaborative expert? |
| AO6 | Plus prior | AO0 with the popularity prior, γ tuned on accuracy | How much of the accuracy is explained by popularity? |
| AO7 | Plus shrinkage | AO0 with hierarchical content shrinkage (I3) | Does shrinkage cost or add overall accuracy? |

**Variants that change how the accuracy-only model is built and trained.** Each is compared with AO0 by paired differences with item-clustered intervals. Core members (★) run on datasets A and B; the others on dataset A.

| ID | Group | Variant | Question it answers |
| :-- | :-- | :-- | :-- |
| AO8 ★ | Gate form | Global learned scalar weights, no conditioning on user or item | Does conditioning add anything over fixed learned weights? |
| AO9 | Gate form | User + item content-aware gate without count features | Does the gate need counts to do well on accuracy? |
| AO10 | Gate form | Hard top-1 routing (sparse mixture of experts) | Is soft mixing better than selecting one expert? |
| AO11 | Gate form | Gradient flows through expert scores into the experts, versus stop-gradient | Does end-to-end training let the gate and an overfit expert reinforce each other? |
| AO12 | Fusion space | Probability-space mixture p = Σ g\_k softmax(s\_k) versus the logit-space weighted sum | Which combination rule is better? |
| AO13 | Fusion space | Representation-level fusion (sum, then MLP or dot product) | Value of score-level user–item matching |
| AO14 ★ | Training scheme | Joint end-to-end training versus staged training (experts trained and frozen, then the gate) | Does staging remove the gate’s trust in overfit experts? |
| AO15 | Training scheme | Per-expert auxiliary losses on versus off | Do the experts need their own supervision? |
| AO16 | Training scheme | Expert dropout (one random expert dropped per example), p ∈ {0, 0.1, 0.3} | Robustness to a missing expert, and its effect on accuracy |
| AO17 ★ | Training length | 15 / 50 / 200 epochs; patience 3 / 10 | Were the preliminary results under-trained? |
| AO18 | Loss | Full cross-entropy / sampled + logQ / BPR / cross-entropy with label smoothing | Effect of the loss on Head and Tail |
| AO19 ★ | Scoring | Unit-norm cosine versus dot product on the item side | Can the architecture express popularity at all? |
| AO20 ★ | Scoring | No item bias / free per-item bias / count-based prior b(n) | How much accuracy is item-level popularity? |
| AO21 | Scoring | Inference-time adjustment s − γ·log n | Post-hoc debiasing versus training-time handling |
| AO22 ★ | Capacity | d\_f ∈ {32, 64, 128, 256}; layers; dropout; weight decay | Is the model over- or under-parameterised for this data size? |
| AO23 | Capacity | Maximum history length {10, 20, 50} | Value of long histories when the mean length is about 8 |
| AO24 | Collaborative expert | Layers {0, 1, 2, 3}; edge dropout {0, 0.2, 0.5} | Does propagation help at all? (0 layers = ID embedding only) |
| AO25 | Semantic expert | Early fusion only (text added to the sequence input, no semantic expert) / separate expert only / both | Where should text enter the model? |
| AO26 | Semantic expert | Text-encoder size; whitening on or off | Does text quality matter for accuracy? |
| AO27 ★ | Data | Training fraction of users 25% / 50% / 100% | Does fusion help more when data are scarce? (H14) |
| AO28 | Data | Refit on train + validation versus train only | Effect of the final refit |
| AO29 | Calibration | Temperature scaling on validation versus none | Effect on log-likelihood and on the ranking |

**Preliminary evidence.** The first four variants were run in the preliminary study (one seed, two tuning trials; test set):

| Variant | Overall NDCG@10 | Head NDCG@10 | Catalog coverage | Head share of top-10 |
| :-- | --: | --: | --: | --: |
| Popularity (reference) | 0.0125 | 0.1858 | — | — |
| AO0 (user gate, three experts) | 0.0065 | 0.0471 | 0.89 | 15.0% |
| AO1 (no text) | 0.0053 | 0.0339 | 0.90 | 13.8% |
| AO2 (no graph) | 0.0134 | 0.1992 | 0.0013 | 99.99% |
| AO3 (equal gate) | 0.0120 | 0.1692 | 0.13 | 78.6% |

Against AO0, removing the graph gave +0.0068 (95% interval \[+0.0055, +0.0082\]), equal weights gave +0.0055 (\[+0.0042, +0.0067\]), and removing text gave −0.0012 (\[−0.0021, −0.0003\]). The two best accuracy numbers (AO2 and AO3) come from models that had **collapsed to popularity** (coverage of 0.13% and 13%, Head share of 99.99% and 78.6%). They score well mostly because popularity scores well, so they say little about the architecture as a recommender, and AO2 reached its best validation score at epoch 1. AO0 itself was about 37% below the best baseline (−0.0038, \[−0.0051, −0.0026\]) and statistically indistinguishable from ID-only SASRec (+0.0009, \[−0.0003, +0.0022\]). Selecting on warm NDCG@10 alone therefore rewards popularity-like solutions, which is why Section 8.8 adds safeguards.

### 8.8 Safeguards

1. **Reference, not rescue.** The accuracy track never replaces a primary model of the main study. P1–P4 are always evaluated on the full AFHE-Rec at γ\*, and the track is specified before any run. A second “accuracy model” introduced after a primary model fails would be a post-hoc change.
2. **Mandatory degeneracy check.** A model is flagged *popularity-collapsed* if the Head share of its top-10 lists exceeds 90% or its catalog coverage is below 1% (thresholds fixed beforehand). Flagged models are reported but excluded from conclusions about architectural capability and from the “who beats whom” ranking of models that are not collapsed.
3. **Beyond-Head accuracy.** Every table reports overall NDCG@10 and **non-Head NDCG@10** (Mid, Tail, Few-shot, Cold), together with coverage, ARP and Head share. Popularity scores close to zero on non-Head items, so this metric exposes collapse directly.
4. **Same comparison set.** All models, including baselines, receive the same budget, seeds, inference and the popularity-prior option PP2, so that accuracy gains from popularity are not mistaken for gains from modelling.
5. **Selection-metric sensitivity.** OB6 checks whether the winner changes with NDCG@10, Recall@20 or MRR as the selection metric.
6. **Reproducibility.** Accuracy-only baselines on dataset R must meet the reference check D0, and every non-degenerate learned model must meet popularity parity D1.
7. **No claims about sparse items.** Results of this track are not cited for any statement about sparse or cold items.
8. **Ensembles are headroom, not competitors.** Ensembles (EN1–EN5) are reported as headroom above single models. The strongest baseline for P3 in the main study is the best **single** model, since AFHE-Rec is a single model.
9. **Test set once** per model and seed, with model selection on validation only.

### 8.9 Reading the Outcomes and Use in the Main Study

| Outcome | Reading | Action |
| :-- | :-- | :-- |
| Text-augmented and hybrid models beat their ID-only counterparts on accuracy | Semantic evidence raises accuracy as well as sparse-item quality (H19) | Keep the semantic expert; report both effects |
| A well-tuned SASRec or GRU4Rec with full cross-entropy matches or beats complex models | Added complexity is not paying for accuracy | Use it as the strongest ID baseline; keep claims modest |
| The best fusion or AO variant beats the best single-evidence model | Fusion pays on accuracy (H20) | Compare which operator wins here and in the main study (Section 7.13) |
| The best fusion does not beat the best single-evidence model | Fusion matters only for sparse items, not for accuracy | Say so explicitly; the sparse-item study carries the claim |
| AO0 is collapsed or below popularity | A training or implementation fault | Return to diagnostics D0–D3; make no accuracy claim |
| A seed or model ensemble is much better than the best single model | Model diversity exists (H21) | Report as headroom; consider stacking as an alternative main model |
| The ranking of models differs between this track and the main study | The operators serve different goals | Report the accuracy–sparse trade-off for every model |
| The ranking differs across datasets (low Kendall τ) | The winner is dataset-dependent (H22) | Report per dataset, not a single global winner |
| The full AFHE-Rec is within δ of the best non-collapsed accuracy-only model | The price of the sparse-item mechanisms is acceptable (H23) | Supports P3 and H8 |
| The full AFHE-Rec is far below it | The sparse-item mechanisms cost too much accuracy | Reduce γ or revisit I2–I4 |
| AO2 > AO0 but AO5 ≈ AO2 | The leakage fix recovers the value of the graph expert | Supports H2 |
| AO2 > AO0 and AO5 < AO2 | The collaborative expert still harms | The leak-free design is insufficient; revisit I5 |
| AO3 ≥ AO0 | A learned user gate adds nothing for accuracy | Report with H6 and H7 |

**Use in the main study.** (i) The best single model of this track, together with popularity, defines the accuracy reference R for the operating-point rule and for P3. (ii) The best non-collapsed AO configuration, chosen on validation only and recorded before the confirmatory runs, sets the default settings of the expert networks in the full AFHE-Rec. (iii) The ranking of fusion operators here shortlists operators for the fusion-family study. (iv) Every model is placed on one combined frontier: accuracy-only NDCG@10 from this track against Sparse Recall@50 from the main study, so that a model that wins on one and loses on the other is visible at a glance. The track runs in Stage 4 and Stage 6 on dataset A with all five seeds, and its core members are repeated on datasets B and C in the confirmatory stage.

---

## 9. Implementation Strategy and Methodological Safeguards

### 9.1 Leakage Controls

- All counts, segments, PCA whitening, popularity statistics and reliability tables are computed from the training split only (or the fold training data during cross-fitting).
- Item text excludes review text and any field derived from other users’ behaviour.
- Collaborative-expert supervision edges are never in the message-passing graph used to score them, and item-blocked folds remove fold items from every training path.
- Test targets are never used for model selection, calibration, γ selection or early stopping. The test set is evaluated once per model and seed.
- Validation-cold items are excluded from the test Cold segment, and a temporal split (S3) checks sensitivity to future information \[37\].

### 9.2 Diagnostic Phase (before any new claim)

The preliminary study showed that implementation and protocol faults can mimic scientific negatives, so a diagnostic phase precedes the main experiments and adds no new component.

| ID | Question | Procedure | Pass criterion |
| :-- | :-- | :-- | :-- |
| D0 | Do baselines reproduce the literature? | Train SASRec, GRU4Rec and LightGCN on dataset R with full ranking | NDCG@10 within about 15% of published values from at least two independent papers; otherwise fix the implementation first |
| D1 | Popularity parity | Validation NDCG@10 of every learned model on dataset A against popularity | Every non-degenerate learned model ≥ popularity; otherwise a training or regularisation fault |
| D2 | Graph leakage | Score each supervised positive with its edge present and removed; retrain with the disjoint split; compare train and validation loss gaps | In-sample vs out-of-sample gap shrinks; the graph expert alone ≥ popularity on warm validation |
| D3 | Loss and negatives | Full CE vs sampled vs sampled + logQ with the same architecture | Head NDCG of a plain SASRec recovers to a substantial fraction of popularity’s; no collapse to a few dozen items |
| D4 | Cold chance check | Training-free semantic kNN and content-only models on both pools | Cold-only-pool NDCG@10 of kNN at least 3× chance; otherwise the text or the split is the problem |
| D5 | Noise floor | 5 seeds of popularity, SASRec, content-only and concatenation fusion | Gives seed SD per metric and segment; fixes δ and the minimum detectable effect |
| D6 | Configuration audit | Record the values of masking probabilities, negative-sampling mode and loss for every run | Documented in the thesis |
| D7 | Power | Using D5 and the bootstrap variance, compute the users needed for the non-inferiority test at δ | If the dataset is too small, increase users before proceeding |
| D8 | Why does the graph expert hurt some fusion set-ups and not others? | Run the concatenation fusion with and without the graph expert, and each gate variant with and without it, under identical settings, epochs and early stopping; compare training and validation curves | The cause (leakage, gate trust, cold simulation, auxiliary loss or early stopping) is identified and documented before the gate is redesigned |

The new architecture is built only when D0–D3 pass. If D0 fails, the problem is the implementation, not a research result.

### 9.3 Fusion Safeguards

- **Gate collapse.** Monitor normalised gate entropy; apply a weight floor ε and an optional entropy term; report between-segment effect sizes.
- **Branch dominance.** Expert scores enter the gate with stop-gradient, and experts are trained with their own losses, so the gate cannot create a shortcut.
- **Calibration.** Expert scores are calibrated with a learned affine map before fusion, so scores on different scales are comparable \[46\].
- **Missing evidence.** A missing expert is excluded from the softmax and is never assigned a zero score (Proposition 2).

### 9.4 Handling Popularity

The thesis does not treat popular recommendations as errors. Popularity enters the model through an explicit prior with a controllable strength. The operating-point rule shows how much sparse-item quality can be gained for a given loss of overall accuracy, and every baseline is also reported with the same prior, so that improvements from the prior cannot be mistaken for improvements from fusion \[32\]–\[34\].

### 9.5 Reproducibility

A staged, scripted pipeline (data → splits → text embeddings → experts → gate → evaluation → analysis) regenerates all tables and figures from stored configurations. Configurations, seeds, splits, logs, tuning histories and model weights are stored and versioned, and code, splits and a data statement are released.

### 9.6 Computational Plan

The preliminary study trained 25 runs on a CPU in about 19 hours, which is insufficient for a 40-trial tuning budget with 5 seeds. The final experiments therefore use a single modern GPU (own, institutional or rented). The text embeddings are computed once. The models are small, so the cost is dominated by tuning and by the K fold-experts of stage 1.

### 9.7 Scope and Boundaries

The thesis studies offline ranking on observed interactions; it makes no claim about true preference, online visibility or business outcomes (Section 1.7). End-to-end fine-tuning of large language models, online exploration and generative retrieval are outside scope, although generative retrieval and LLM-based recommenders are included as comparators where feasible \[11\], \[13\].

### 9.8 Confirmatory Discipline

Design decisions informed by the preliminary study used its test set, so that study is exploratory. To keep the final claims valid:

- **Freeze in writing before any confirmatory run:** segment definitions, δ, P1–P4, H1–H23 and their status, the baseline list, search spaces and budgets, seeds, the γ rule and the tier of every experiment, in a time-stamped repository tag or a public pre-registration†.
- **Use fresh data:** a new user sample on dataset A (disjoint from the preliminary users, with new held-out cold items), plus datasets B and C. Development results on A are labelled exploratory.
- **Deviation log:** every change after freezing is listed with a reason.
- **Selection:** the reported model is chosen on validation only.

### 9.9 Threats to Validity

| Threat | Handling |
| :-- | :-- |
| Observed interactions reflect exposure, not preference (construct) | State explicitly; claim only offline ranking of observed future interactions \[30\], \[35\] |
| Simulated cold-start (construct) | Organic new-item split S2 and dataset C |
| Leakage through counts, whitening, text, graph or folds (internal) | Training-only statistics; disjoint message/supervision edges; item-blocked folds with fold items fully removed; temporal-split check |
| Implementation faults produce false negatives (internal) | Diagnostic phase D0–D3 before new claims |
| Unequal tuning (internal) | Equal trials and search-space size; prior-augmented variants; dropped models dropped everywhere |
| Prior added to the proposed model only (internal) | Every baseline also receives the prior and a γ search |
| Differences come from training or set-up rather than from the fusion mechanism (internal) | Fusion-family study with matched budgets, the gate × training design, accuracy-only ablations and diagnostic D8 (Sections 7.13, 8) |
| Test-set reuse (statistical) | Fresh confirmatory data and a frozen protocol |
| Seed variance, small segments, multiplicity (statistical) | 5 seeds, two-level and item-clustered bootstrap, Holm and BH control, effect sizes |
| Conclusions depend on the metric, the cut-off K or an assumed exposure model (statistical) | Fixed primary cut-offs, the robustness grid of H18, and sensitivity of debiased metrics to ρ (Sections 7.14, 7.19) |
| One text-rich domain family (external) | Datasets B and C; text-degradation test |
| Stacking shift between fold experts and final experts (method) | Ablation G5 reports the gap |

### 9.10 Risks and Publication Outcomes

| Risk | Handling |
| :-- | :-- |
| Cold items remain at chance in the full-catalog pool | Report the cold-only pool and the warm/cold calibration gap; the calibration analysis becomes a contribution |
| Learned gate is no better than the rule or than concatenation | Report H6, H7 and H16 as negative; the contribution rests on I1, I3, I4 and the diagnostic evaluation |
| Small sparse-item headroom (the preliminary oracle gave 1.18× on Sparse with weak experts) | Improve the experts first (I3, I5, stronger text encoder); report absolute and relative effects with intervals |
| A drop in overall accuracy is explained away as the price of recommending less popular items | The explanation is accepted only if sparse quality rises and the model is not Pareto-dominated; soft-hit, unique-hit and judged-relevance checks (Section 7.19) |
| Reviewers ask for language-model-era comparisons | Include the LLM-embedding variant, TIGER if feasible, and a discussion of generative and LLM-based recommenders \[11\], \[13\], \[17\] |

**Two publishable outcomes.** *Outcome A (positive):* a method paper with I1–I4, supported by H8 and H10 on at least two datasets. *Outcome B (mixed or negative):* a rigorous diagnostic study, “When does adaptive evidence fusion help sparse-item recommendation?”, built on the preliminary failure analysis (a gated model dominated by concatenation, popularity-blind scoring, in-sample gating, untestable margins), the diagnostic phase, the fusion-family study and the ablations. Both are defensible if the protocol is sound; acceptance cannot be guaranteed.

### 9.11 Ethical Considerations

The data are public, pseudonymous review logs. No attempt is made to identify individuals, and no demographic inference is performed. Promoting items on text alone can favour misleading or low-quality listings, so case studies check for such effects. Exposure changes are discussed as potential effects, not as measured welfare outcomes.

---

## 10. Definition of Key Terms

- **Evidence.** Information that supports a judgement about whether an item suits a user: semantic (item text), sequential (the user’s recent trajectory) or collaborative (the interaction graph).
- **Low-interaction item.** An item with a small number of training interactions (Tail and Few-shot segments).
- **Cold item.** An item with no training interactions. *Simulated* cold items have their interactions removed from training; *organic* new items first appear after a time cutoff.
- **Segment.** A group of items defined from training counts only (Head, Mid, Tail, Few-shot, Cold). The **Sparse aggregate** is Tail ∪ Few-shot ∪ Cold.
- **Expert.** A scorer that produces a user–item score from one kind of evidence. AFHE-Rec has a semantic, a sequential and a collaborative expert.
- **Availability mask.** An indicator of whether an expert has evidence for an item; unavailable experts are excluded from the gate.
- **Reliability feature.** A signal that tells the gate how trustworthy an expert is for a candidate, such as counts, text quality, the shrinkage weight and the out-of-fold reliability of the expert in the item’s count bin.
- **Hierarchical content shrinkage.** An item representation equal to a content prediction plus a residual weighted by the amount of behavioural evidence; the posterior mean of a simple hierarchical model \[45\].
- **Out-of-fold score.** A score produced by a model that was not trained on the example being scored.
- **Item-blocked cross-fitting.** Training the experts several times, each time with one block of items fully removed, so that scores for that block come from experts that have truly never seen those items \[43\], \[44\].
- **Gate.** A network that produces weights over the available experts for a given user–item pair.
- **Calibration.** A learned mapping that puts scores from different experts on a comparable scale \[46\].
- **Popularity prior.** An explicit item-level term, predicted from content and count, added to the fused score with strength γ.
- **Operating point.** The value of γ chosen by maximising sparse-item quality subject to a certified bound on overall accuracy.
- **Non-inferiority margin (δ).** The largest relative loss in overall NDCG@10 that is accepted as “preserving accuracy”, fixed beforehand from a power analysis \[51\].
- **Fusion family.** A fusion operator defined by its level (early, mid, late), its weighting, its handling of missing evidence and its training scheme, applied to the same three experts (Section 7.13). `concat_fusion` is the concatenation member.
- **Stacking.** A second-stage model trained on out-of-fold scores of first-stage models \[43\].
- **Accuracy-only reference family.** Variants of the architecture with all sparse-item machinery switched off, used to locate where accuracy is gained or lost (Section 8.7).
- **Popularity-collapsed.** A variant whose top-10 lists are more than 90% Head items or whose catalog coverage is below 1%.
- **Pareto dominance.** Model A dominates model B if A is at least as good on both overall accuracy and sparse quality and strictly better on one.
- **Unique hit.** A (user, target) pair retrieved in the top-K by one model and not by another (Section 7.19).
- **Soft hit.** A recommendation within the neighbourhood of the target (same product group, or same leaf category with high text similarity), not necessarily the target itself.
- **Cold-to-warm ranking probability (CWP).** The share of warm candidates that a cold target outranks; 0.5 is chance.
- **Mean percentile rank (MPR).** The mean of rank divided by pool size over targets.
- **Oracle router and routing regret.** A diagnostic that picks, for each case, the expert that ranks the target best, and the NDCG gap between the gate and this oracle.
- **Shapley value and synergy.** The average marginal contribution of an expert over all orders of adding experts, and the interaction between two experts (Section 7.13).
- **Full-catalog pool / cold-only pool.** Candidate sets for ranking: all items, or only cold items.
- **Leakage.** Information from the test targets, from supervised edges or from other users’ behaviour entering a model through a path that would not exist at deployment \[37\].
- **Accuracy-only track.** An evaluation of all models without cold simulation, sparse-item machinery or cold-start features, focused on accuracy and precision (Section 8).
- **Future-window protocol.** Evaluation with the user’s next W interactions as a set of targets, so that precision is informative (Section 8.4).
- **Win matrix and Bradley–Terry strength.** The paired comparison of every model with every other model, and a strength score estimated from such comparisons \[72\] (Section 8.5).
- **Ensemble headroom.** The accuracy gap between the best single model and the best ensemble (Section 8.6).

---

## 11. Research Stages and Timeline

The work is organised in gated stages. A stage starts only when the gate of the previous stage is met, so the order, not the calendar, controls progress. Items are marked by tier (Section 4.4): Stages 1–7 complete the core and required-infrastructure items first, and extended items are scheduled only after the gate of Stage 6 is met.

| Stage | Focus | Main activities | Deliverable | Gate to proceed |
| :-- | :-- | :-- | :-- | :-- |
| 1 | Foundations | Literature review; dataset construction (Section 6.2); text embeddings; scripted pipeline | Clean datasets A, B, C, R with statistics; reproducible pipeline | Data statistics and splits documented; no leakage found in the audit (Section 9.1) |
| 2 | Diagnostic phase | D0–D8 (Section 9.2) | Diagnostic report; noise floor; power analysis; margin δ | D0–D3 passed; cause of the graph effect identified (D8) |
| 3 | Baselines | Full tuning (about 40 trials), 5 seeds; calibration, boosting and prior-augmented baselines; concatenation fusion F0 | Baseline tables with chance levels and the first dominance matrix | Baselines reproduce reference values and meet popularity parity |
| 4 | Experts and representation | Hierarchical shrinkage; leak-free collaborative expert; stronger text encoders; encoder selection; accuracy-only track for all models (Section 8) | Expert tables; ablations R1–R5, E1–E6, X1–X4; accuracy-only results | Each expert is at least as good as its matching baseline on validation; the best non-collapsed accuracy-only configuration is chosen |
| 5 | Fusion | Masked, calibrated, reliability-aware gate; item-blocked cross-fitting; popularity prior and operating point; fusion-family study | Full AFHE-Rec; γ-frontier; fusion-family results | Gate is not collapsed; routing regret computed |
| 6 | Development experiments | Dataset A development runs; ablation program; behaviour and relevance analyses (Sections 7.18, 7.19); accuracy-track ablations (Section 8.6) | Exploratory results; locked configuration | Configuration and analysis plan frozen in writing (Section 9.8) |
| 7 | Confirmatory evaluation | Fresh users on A, plus B and C; H1–H23; P1–P4 | Confirmatory results with intervals | Protocol followed; deviations logged |
| 8 | Analysis and writing | Interpretation, case studies, limitations, thesis and journal manuscript | Thesis text; manuscript; released code | Internal review complete |

---

## 12. References

References marked † were added from memory and must be checked (authors, venue, year) before submission.

&#91;1\] Ricci, F., Rokach, L., & Shapira, B. (Eds.). (2022). *Recommender Systems Handbook* (3rd ed.). Springer.

&#91;2\] Kang, W.-C., & McAuley, J. (2018). Self-Attentive Sequential Recommendation. *ICDM*.

&#91;3\] Sun, F., et al. (2019). BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer. *CIKM*.

&#91;4\] Liu, C., et al. (2024). Mamba4Rec: Towards Efficient Sequential Recommendation with Selective State Space Models. arXiv:2403.03900.

&#91;5\] Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752.

&#91;6\] Hidasi, B., et al. (2016). Session-based Recommendations with Recurrent Neural Networks. *ICLR*.

&#91;7\] He, X., et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. *SIGIR*.

&#91;8\] Hou, Y., et al. (2022). Towards Universal Sequence Representation Learning for Recommender Systems (UniSRec). *KDD*.

&#91;9\] Hou, Y., et al. (2023). Learning Vector-Quantized Item Representation for Transferable Sequential Recommenders (VQ-Rec). *WWW*.

&#91;10\] † Li, J., et al. (2023). Text Is All You Need: Learning Language Representations for Sequential Recommendation (Recformer). *KDD*.

&#91;11\] † Rajput, S., et al. (2023). Recommender Systems with Generative Retrieval (TIGER). *NeurIPS*.

&#91;12\] Geng, S., et al. (2022). Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5). *RecSys*.

&#91;13\] Bao, K., et al. (2023). TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation. *RecSys*.

&#91;14\] Yuan, Z., et al. (2023). Where to Go Next for Recommender Systems? ID- vs. Modality-based Recommender Models Revisited. *SIGIR*.

&#91;15\] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. *EMNLP-IJCNLP*.

&#91;16\] † Xiao, S., et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE). arXiv:2309.07597.

&#91;17\] Wu, L., et al. (2024). A Survey on Large Language Models for Recommendation. *World Wide Web*.

&#91;18\] Ma, J., et al. (2018). Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts. *KDD*.

&#91;19\] † Shazeer, N., et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. *ICLR*.

&#91;20\] Arevalo, J., et al. (2017). Gated Multimodal Units for Information Fusion. *ICLR Workshop*.

&#91;21\] Volkovs, M., Yu, G., & Poutanen, T. (2017). DropoutNet: Addressing Cold Start in Recommender Systems. *NeurIPS*.

&#91;22\] † Zhu, Z., et al. (2020). Recommendation for New Users and New Items via Randomized Training and Mixture-of-Experts Transformation (Heater). *SIGIR*.

&#91;23\] † Huang, F., et al. (2023). Aligning Distillation For Cold-start Item Recommendation (ALDI). *SIGIR*.

&#91;24\] † Wei, Y., et al. (2021). Contrastive Learning for Cold-Start Recommendation (CLCRec). *ACM Multimedia*.

&#91;25\] † Jang, S., et al. (2020). CITIES: Contextual Inference of Tail-Item Embeddings for Sequential Recommendation. *ICDM*.

&#91;26\] † Kim, K., et al. (2023). MELT: Mutual Enhancement of Long-Tailed User and Item for Sequential Recommendation. *SIGIR*.

&#91;27\] † Liu, Q., et al. (2024). LLM-ESR: Large Language Models Enhancement for Long-tailed Sequential Recommendation. *NeurIPS*.

&#91;28\] † Item cold-start recommendation survey with side information (select the most recent survey after the literature search; candidate: Glisovic et al., 2025).

&#91;29\] Klimashevskaia, A., et al. (2024). A Survey on Popularity Bias in Recommender Systems. *User Modeling and User-Adapted Interaction*.

&#91;30\] Chen, J., et al. (2023). Bias and Debias in Recommender System: A Survey and Future Directions. *ACM Transactions on Information Systems*.

&#91;31\] Schnabel, T., et al. (2016). Recommendations as Treatments: Debiasing Learning and Evaluation. *ICML*.

&#91;32\] † Yi, X., et al. (2019). Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations. *RecSys*.

&#91;33\] † Zhang, Y., et al. (2021). Causal Intervention for Leveraging Popularity Bias in Recommendation (PDA). *SIGIR*.

&#91;34\] † Wei, T., et al. (2021). Model-Agnostic Counterfactual Reasoning for Eliminating Popularity Bias in Recommender System (MACR). *KDD*.

&#91;35\] Steck, H. (2010). Training and Testing of Recommender Systems on Data Missing Not at Random. *KDD*.

&#91;36\] Krichene, W., & Rendle, S. (2020). On Sampled Metrics for Item Recommendation. *KDD*.

&#91;37\] Ji, Y., et al. (2023). A Critical Study on Data Leakage in Recommender System Offline Evaluation. *ACM Transactions on Information Systems*.

&#91;38\] Rendle, S., et al. (2020). Neural Collaborative Filtering vs. Matrix Factorization Revisited. *RecSys*.

&#91;39\] Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches. *RecSys*.

&#91;40\] † Sun, Z., et al. (2020). Are We Evaluating Rigorously? Benchmarking Recommendation for Reproducible Evaluation and Fair Comparison. *RecSys*.

&#91;41\] † Klenitskiy, A., & Vasilev, A. (2023). Turning Dross Into Gold Loss: is BERT4Rec really better than SASRec? *RecSys*.

&#91;42\] † Petrov, A., & Macdonald, C. (2022). A Systematic Review and Replicability Study of BERT4Rec for Sequential Recommendation. *RecSys*.

&#91;43\] † Wolpert, D. H. (1992). Stacked Generalization. *Neural Networks*, 5(2).

&#91;44\] † Chernozhukov, V., et al. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. *The Econometrics Journal*.

&#91;45\] † Efron, B., & Morris, C. (1973). Stein’s Estimation Rule and Its Competitors — An Empirical Bayes Approach. *Journal of the American Statistical Association*.

&#91;46\] Guo, C., et al. (2017). On Calibration of Modern Neural Networks. *ICML*.

&#91;47\] Hou, Y., et al. (2024). Bridging Language and Items for Retrieval and Recommendation (Amazon Reviews 2023). arXiv:2403.03952.

&#91;48\] Ni, J., Li, J., & McAuley, J. (2019). Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects. *EMNLP-IJCNLP*.

&#91;49\] Covington, P., Adams, J., & Sargin, E. (2016). Deep Neural Networks for YouTube Recommendations. *RecSys*.

&#91;50\] Li, L., et al. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. *WWW*.

&#91;51\] Schuirmann, D. J. (1987). A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*.

&#91;52\] Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.

&#91;53\] Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*.

&#91;54\] † Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate. *Journal of the Royal Statistical Society B*.

&#91;55\] † Akiba, T., et al. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD*.

&#91;56\] Hidasi, B., & Karatzoglou, A. (2018). Recurrent Neural Networks with Top-k Gains for Session-based Recommendations. *CIKM*.

&#91;57\] Fang, H., et al. (2020). Deep Learning for Sequential Recommendation: Algorithms, Influential Factors, and Evaluations. *ACM Transactions on Information Systems*.

&#91;58\] † Steck, H. (2018). Calibrated Recommendations. *RecSys*.

&#91;59\] † DerSimonian, R., & Laird, N. (1986). Meta-analysis in Clinical Trials. *Controlled Clinical Trials*, 7(3).

&#91;60\] † Higgins, J. P. T., & Thompson, S. G. (2002). Quantifying Heterogeneity in a Meta-analysis. *Statistics in Medicine*, 21(11).

&#91;61\] † Kruschke, J. K. (2018). Rejecting or Accepting Parameter Values in Bayesian Estimation. *Advances in Methods and Practices in Psychological Science*, 1(2).

&#91;62\] † McAuley, J., Pandey, R., & Leskovec, J. (2015). Inferring Networks of Substitutable and Complementary Products. *KDD*.

&#91;63\] Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed., Ch. 7, optimism of the training error). Springer.

&#91;64\] † Steck, H. (2011). Item Popularity and Recommendation Accuracy. *RecSys*.

&#91;65\] † Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *SIGIR*.

&#91;66\] † Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*. (Shapley values: Shapley, L. S., 1953.)

&#91;67\] † Hinton, G. E. (2002). Training Products of Experts by Minimizing Contrastive Divergence. *Neural Computation*, 14(8).

&#91;68\] † Rendle, S. (2010). Factorization Machines. *ICDM*.

&#91;69\] † Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *NeurIPS*.

&#91;70\] † Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS*.

&#91;71\] † Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research*, 7.

&#91;72\] † Bradley, R. A., & Terry, M. E. (1952). Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons. *Biometrika*, 39.

&#91;73\] † Xie, X., et al. (2022). Contrastive Learning for Sequential Recommendation (CL4SRec). *ICDE*.

&#91;74\] † Li, J., Wang, Y., & McAuley, J. (2020). Time Interval Aware Self-Attention for Sequential Recommendation (TiSASRec). *WSDM*.

&#91;75\] † Zhou, K., et al. (2020). S3-Rec: Self-Supervised Learning for Sequential Recommendation with Mutual Information Maximization. *CIKM*.

&#91;76\] † Zhang, T., et al. (2019). Feature-level Deeper Self-Attention Network for Sequential Recommendation (FDSA). *IJCAI*.

---

## 13. Appendices

### Appendix A — Architecture Overview

```
 Item text x_i ─► frozen encoder ─► whitened t̂_i ─► T(·) ─► μ_i   (content prior)
                                                     │
 Interactions ─► n_i ────────────────────────────────┤   λ_i = n_i / (n_i + κ_i)
                                                     ▼
                              ē_i = μ_i + λ_i · δ_i      (hierarchical shrinkage)
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
  S: semantic expert        Q: sequential expert       C: collaborative expert
  user text profile ·       encoder(ē of history)      LightGCN, self-loops,
  t̂_i (cosine)             · ē_i (dot product)        disjoint message/supervision
        └──────────────┬───────────┴──────────────┬─────────┘
                       ▼
   reliability features r(u,i): counts, text quality, λ_i, semantic coverage,
   out-of-fold reliability ρ_k(count bin)  ─► availability-masked softmax gate
                       │
                       ▼
   s(u,i) = γ·b(i) + Σ_{k∈A(i)} g_k · (α_k·s_k + β_k)      b(i) = content + count prior
                       │
                       ▼
                    Top-K list          (γ chosen by the non-inferiority rule)
```

### Appendix B — Search Spaces

| Component | Space |
| :-- | :-- |
| Fusion dimension d\_f; text dimension d\_t | d\_f ∈ {64, 128, 256}; d\_t ∈ {128, 256} |
| Learning rate; weight decay; dropout | lr ∈ \[3e-4, 3e-3\] (log); wd ∈ {0, 1e-6, 1e-5}; dropout ∈ {0.1, 0.2, 0.3, 0.5} |
| Sequence encoder | GRU (with the improved losses of \[56\]), SASRec (2 layers, 2 heads), Mamba |
| Shrinkage | Prior scale of κ; penalty ρ on δ; p\_δ ∈ {0, 0.1, 0.2, 0.3}; distillation weight ∈ {0, 0.1, 0.5} |
| Collaborative expert | Layers ∈ {1, 2, 3}; message fraction ∈ {0.6, 0.75, 0.9} |
| Gate | Hidden size ∈ {32, 64}; weight floor ε ∈ {0, 0.02}; entropy weight ∈ {0, 0.01, 0.05}; folds K ∈ {3, 5} |
| Fusion-family members | Concatenation scorer depth ∈ {1, 2}; stacking ranker size (small MLP or tree count); expert-dropout p ∈ {0.1, 0.3}; attention heads ∈ {1, 2} |
| Prior | γ grid 0 to 1.5 in steps of 0.1; size of the ψ basis |
| Budget | 40 trials per model, up to 200 epochs, patience 10, 5 final seeds |

### Appendix C — Pre-specified Analysis Checklist

**Data and protocol**

- [ ] Diagnostic phase D0–D3 passed and D8 completed before the gate is redesigned
- [ ] Noise floor (D5) and power analysis (D7) done; δ fixed and written down
- [ ] Segment definitions frozen from training counts
- [ ] Validation-cold disjoint from test-cold and excluded from the test Cold segment
- [ ] Fresh confirmatory data (new users on A, plus B and C); seeds saved
- [ ] Tier (core / required / extended) recorded for every experiment; extended items not completed are listed as limitations

**Baselines and tuning**

- [ ] Baseline list, prior-augmented variants, search spaces and budgets frozen; all models equal
- [ ] Cold-item offset and count-penalty baselines tuned on validation only and included in the strongest-baseline selection for P1 and P2
- [ ] Strongest baseline chosen among all baselines, including popularity
- [ ] Fusion-family variants use the same experts and inputs, parameter budgets within ±10%, and the same tuning budget and seeds

**Metrics and statistics**

- [ ] P1–P4 and H1–H23 recorded with their status (confirmatory or exploratory) before confirmatory runs; Holm, intersection–union and BH plans recorded
- [ ] Primary cut-offs fixed beforehand: Sparse Recall@50, cold-only-pool Recall@20, overall and warm-macro NDCG@10
- [ ] Chance levels printed beside every segment table; comparisons within about three times chance labelled uninformative
- [ ] CWP, MPR, target log-likelihood and sparse precision reported as secondary
- [ ] Head and Mid guardrail margins set from the power analysis and reported descriptively if underpowered
- [ ] At least 5 seeds, at least 30 tuning trials, margin greater than twice the seed SD (checked, not auto-passed)

**Accuracy-only track and behaviour analyses**

- [ ] Degeneracy thresholds (Head share > 90%, coverage < 1%) and non-Head NDCG@10 reported for every accuracy-only variant
- [ ] Accuracy-only ablations compared with AO0 by paired differences; the best non-collapsed configuration is chosen on validation only
- [ ] Warm-up curves: count bins, crossover n\*, shrinkage midpoint κ̄ and gate weights reported
- [ ] History-length strata frozen from training quantiles before any run
- [ ] Bought-together or similar fields used only to label analyses, never as input
- [ ] Accuracy-only track uses no cold simulation (p\_cold = 0, p\_hist = 0) and no count, availability or cold-start features for any model
- [ ] All models of Section 8.3 tuned with the same budget and seeds; ensembles reported as headroom, not as competitors
- [ ] Win matrix, Bradley–Terry strengths and top tier reported per dataset; Kendall τ across datasets and seeds
- [ ] Future-window size W and the precision protocol fixed before any run
- [ ] Selection-metric sensitivity (OB6) and popularity-prior variants (PP2) reported for every model

**Relevance, dominance and fusion-family analyses**

- [ ] Dominance matrix and frontier reported for every model; a score drop is interpreted as a trade-off only if Sparse quality rises
- [ ] Unique-hit, overlap and oracle-union analyses computed on Sparse targets at equal K
- [ ] Debiased metrics reported with the assumed exposure exponents ρ, and their sensitivity stated
- [ ] Soft-hit neighbourhood and threshold τ fixed on validation; judged-relevance protocol and raters or judge validation documented
- [ ] Expert-subset lattice and Shapley values computed per segment; the graph expert’s contribution reported for every fusion family
- [ ] Error taxonomy shares reported per model

**Reporting**

- [ ] Deviation log kept; negative and mixed results reported
- [ ] Code, configurations, splits and a data statement released

### Appendix D — Preliminary Study Summary

The preliminary study used the Amazon Reviews 2023 Electronics data \[47\], \[48\], all-MiniLM-L6-v2 text embeddings \[15\], full-catalog ranking, one seed and two tuning trials per model on a CPU. All intervals are 95% bootstrap intervals over test users and exclude training noise. The study is exploratory (Section 1.3).

| Quantity | Value |
| :-- | :-- |
| Overall NDCG@10 | Popularity 0.0125; concatenation fusion 0.0104; SASRec with text 0.0101; text-only 0.0100; GRU4Rec 0.0062; SASRec ID-only 0.0056; three-branch gated prototype 0.0020; LightGCN 0.0017; prototype without the graph 0.0114 |
| Sparse NDCG@10 | Best GRU-based variant 0.0032; prototype without the graph 0.0030; GRU4Rec 0.0027; text-only 0.0020; concatenation fusion 0.0019; three-branch gated prototype 0.0014 |
| Cold NDCG@10 | Chance 0.00037; text-only 0.0004; best variant 0.0011; all others about 0 |
| Concatenation fusion versus gated prototype | Parameters 2,929,864 versus 2,939,883; overall 0.0104 versus 0.0020; Mid 0.0406 versus 0.0039; validation (warm) 0.0147 versus 0.0033; top-10 slots: 76% Mid for concatenation, about 62% Tail and 14% Few-shot for the gated prototype |
| Text vs ID-only (Sparse) | +0.0019, 95% interval \[+0.0014, +0.0024\] |
| Graph removal from the gated prototype (overall) | +0.0094, interval \[+0.0082, +0.0107\] |
| Gate | Normalised entropy 0.42; Spearman(log(1+n), semantic weight) = −0.83; mean weight on the masked collaborative branch for cold items 0.264; count-only gate equal to content-aware gate (difference +0.0001, not significant) |
| Diagnostic oracle (best prototype model per segment) | Overall ≈ 0.0243; Sparse ≈ 0.0038 (uses test numbers; not a result) |
| Exposure of the gated prototype | Coverage 0.89; Gini 0.56; cold exposure share 0.14% |
| Efficiency (CPU, full ranking) | Gated prototype 6.4 ms per user; concatenation fusion 1.6 ms per user |
| Set-up | One seed; two tuning trials per model; 15 epochs, patience 3; 25 final runs in about 19 hours on a CPU |
