# Master's Thesis Proposal

**Refined Title:** Adaptive Fusion of Heterogeneous Evidence in Sequential Recommendation for Low-Interaction and New Items: Improving Sparse-Item Ranking Quality while Preserving Overall Accuracy

**Framework Name:** AFHE-Rec (Adaptive Fusion of Heterogeneous Evidence for Recommendation)

*Revision note: This version keeps the section structure of the original proposal (Sections 1–12) and fills the numbering gaps (Section 6 and the missing sub-sections). The architecture, evaluation protocol, hypotheses, baselines, scope and timeline were revised to fix weaknesses identified during review. All changes are summarized in Section 7.17 and Appendix F. References marked † must have their bibliographic details verified before submission.*

---

## 1. Problem Statement

### 1.1 Background and Research Context
Recommender systems are an essential component of modern digital platforms, particularly e-commerce, media streaming, social networks, and online information services [1]. Their objective is to identify items likely to be relevant to a user within a large catalog. As user behavior is increasingly sequential and dynamic, sequential recommender systems model the order and evolution of interactions rather than treating preferences as static profiles [2], [3], [10].

Collaborative filtering derives recommendations mainly from historical user–item interactions [8]. Such behavioral data are valuable but highly unevenly distributed: a small number of popular items account for a large share of interactions, while most items receive very few. This imbalance produces the long-tail problem and can lead to popularity concentration in recommendation lists [5].

Popularity bias is not simply the fact that popular items are recommended. Popular items can be legitimately relevant. The concern arises when popularity is favored to an extent that reduces recommendation value or systematically limits the exposure of other relevant items [5], [6], [23]. This thesis therefore does **not** assume that recommending popular items is undesirable. It asks whether a model can keep overall ranking accuracy while ranking relevant low-interaction and new items better, by adaptively fusing heterogeneous evidence.

A related challenge is item cold-start. When an item has little or no interaction history, collaborative models lack the behavioral evidence needed to learn a useful representation. Recent surveys identify item cold-start as a persistent problem in e-commerce and stress the role of side information for new items [7].

The central difficulty is an **evidence imbalance**:

- Popular item: $\text{many interactions} \rightarrow \text{strong collaborative signal}$ [8].
- Low-interaction or new item: $\text{few/no interactions} \rightarrow \text{weak/zero collaborative signal}$ [7].
- Yet the item usually still has a title, brand, category, and description [9], [14], [29]. Consequently:

$$\boxed{\text{Low interaction} \not\Rightarrow \text{Low information}}$$

This asymmetry motivates the research.

### 1.2 Sequential Recommendation and the Need for Multiple Evidence Sources
Sequential recommendation adds the user's current behavioral trajectory. For example, the sequence $\text{Laptop} \rightarrow \text{Gaming Mouse} \rightarrow \text{Mechanical Keyboard} \rightarrow \text{Monitor}$ carries information about current intent that an item popularity count cannot represent [2], [3].

SASRec [2] and BERT4Rec [3] showed the value of modeling sequential dependencies. Mamba4Rec [4] applied selective state-space models [13] to sequential recommendation as an efficient alternative to attention. However, sequential modeling alone does not solve item cold-start: a sequence model can summarize the user's recent interests, but it still needs a meaningful representation of each candidate item [7], [9].

This motivates three complementary sources of evidence:

- **Semantic evidence** — what the item *is* (text metadata encoded by a pretrained language model) [9], [14], [29];
- **Sequential evidence** — what the user currently *appears to want* (sequence model over recent behavior) [2], [3], [4];
- **Collaborative evidence** — what the *interaction structure* says about the user–item relationship (graph model) [8].

### 1.3 The Gap Between the Current and Desired States
Current research offers strong individual tools:

- Sequential models for dynamic user behavior [2], [3], [4], [10];
- Graph models for collaborative relationships [8];
- Pretrained language models for semantic item representations [9], [14], [15], [16];
- Text-plus-ID hybrid models [15], [20], and gated multimodal fusion in general [22];
- Popularity-bias and evaluation research [5], [6], [18], [23].

However, evidence sources are not equally reliable for every candidate item:

| Candidate | Semantic evidence | Sequential evidence | Collaborative evidence |
| :--- | :--- | :--- | :--- |
| Popular laptop | Strong | Strong | Very strong |
| Low-interaction (tail) keyboard | Strong | Strong | Weak |
| New smartwatch (cold-start) | Strong | Strong | Unavailable |

A fixed fusion rule implicitly assumes that the usefulness of each source is the same for all candidates. The desired state is **availability-aware, candidate-level adaptive fusion**: the model decides, for each user–item pair, how much to trust each source, given how much evidence exists for that item and user [17], [22].

Existing hybrid models typically combine text and ID evidence with fixed or content-conditioned rules and do not condition the weights on explicit evidence-availability signals while being trained to handle missing evidence [20], [21], [22]. This leaves the following central research problem:

$$\boxed{\text{Can availability-aware adaptive fusion of heterogeneous evidence improve ranking quality for low-interaction and new items in sequential recommendation without sacrificing overall accuracy?}}$$

### 1.4 Core Research Idea
AFHE-Rec combines:

- A **frozen pretrained language encoder** for item semantic representations [9], [14], [31];
- A **Mamba-based sequential encoder** for user behavior trajectories [4], [13] (encoder-agnostic: SASRec/GRU4Rec can be substituted [2], [19]);
- **LightGCN** for collaborative structure [8];
- **Projection layers** that map heterogeneous representations into a common unit-normalized fusion space;
- A **lightweight availability-aware gating network** that determines, per user–item candidate, how much each evidence source contributes [17], [22];
- **Simulated-cold training** (random masking of collaborative and ID evidence during training) so that the gate actually learns to route around missing evidence [21].

The three branches are **not** independent recommenders producing three separate lists. For each candidate pair $(u,i)$ the model computes three branch relevance scores in a shared space, the gate produces weights from evidence-availability features, and a single fused score ranks the candidate:

$$s_L(u,i), \quad s_M(u,i), \quad s_G(u,i)$$

$$[g_L, g_M, g_G] = \text{Softmax}\left(\text{MLP}_g\left([\,c_{u,i} \parallel \text{sg}(s_L) \parallel \text{sg}(s_M) \parallel \text{sg}(s_G) \parallel \psi_i \parallel \psi_u\,]\right)\right)$$

$$s(u,i) = g_L\, s_L(u,i) + g_M\, s_M(u,i) + g_G\, s_G(u,i)$$

where $c_{u,i}$ are inexpensive evidence-availability features, $\text{sg}(\cdot)$ is stop-gradient, and $\psi_i,\psi_u$ are low-dimensional content summaries (Section 7.8). Top-$K$ items are selected by $s(u,i)$. The gating idea draws on Multi-gate Mixture-of-Experts [17] and gated multimodal units [22], but routes **evidence sources per candidate according to availability**, rather than routing tasks or modalities by content alone.

### 1.5 Practical Example
Consider a user with the sequence $\text{MacBook} \rightarrow \text{AirPods} \rightarrow \text{iPhone}$ and a new candidate item, an Apple Watch with very few interactions. The semantic branch recognizes that its text belongs to the same product ecosystem. The sequential branch indicates strong recent interest in similar devices. The graph branch has little evidence because the item has few interactions. An *illustrative* gate output might be:

$$g_L = 0.45, \qquad g_M = 0.40, \qquad g_G = 0.15$$

For a popular laptop the same gate would be expected to shift weight toward the collaborative branch. (These numbers are illustrative only; the real behavior is an empirical question tested in Section 7.15.) The point is that **a relevant cold item can compete** on its content and the user's trajectory; it is not boosted by a manual rule.

### 1.6 Scope of Claims
To keep conclusions defensible, the thesis makes the following explicit limits:

- The data record **observed interactions under platform exposure**, not true user preference. The thesis therefore claims improvement in *offline ranking quality of observed future interactions*, not "user desire" or real-world visibility [23], [26].
- "Visibility" is operationalized through ranking metrics and exposure metrics (coverage, exposure share by segment) computed on recommendation lists. Real visibility gains for users require online experiments, which are out of scope.
- Cold-start is **simulated** by removing items' interactions from training. This approximates, but does not equal, real new products (Section 8.8).
- Results come from Amazon-style, text-rich data and may not hold where item text is poor.

---

## 2. Literature Review

### 2.1 Sequential Recommendation
Sequential recommendation models preferences as an ordered sequence of interactions. GRU4Rec used recurrent networks for session-based recommendation [19]. SASRec introduced self-attention for long- and short-term dependencies [2]. BERT4Rec used bidirectional Transformers with masked-item prediction [3]. Surveys document the development of these architectures [10]. Mamba4Rec applies selective state-space models, which offer linear-time sequence processing [4], [13]. Note that when user histories are short (as in the data of this thesis, about six training interactions per user), the efficiency advantage of state-space models is limited, so the thesis treats the sequence encoder as replaceable and compares it with SASRec and GRU4Rec.

### 2.2 Graph-Based Collaborative Filtering
LightGCN simplifies graph convolution for collaborative filtering by removing feature transformation and nonlinearity and propagating embeddings over the user–item graph [8]. It is strong for items with many interactions, but it is transductive: an item with no edges in the training graph has no learned embedding, so it cannot be represented without side information [7], [8].

### 2.3 Language Models and Semantic Recommendation
Pretrained language models extract semantic representations from item text [9]. Several approaches reformulate recommendation as language processing [14], learn transferable text-based item representations [15], [20], or tune large language models for recommendation [16]. Evidence suggests that modality-based item encoders can be competitive with ID-based ones [29]. In AFHE-Rec, the language model is a **frozen feature extractor**: item embeddings $t_i = \text{Encoder}(x_i)$ are computed once offline, which keeps cost low and provides evidence when collaborative signals are sparse [31]. End-to-end language-model fine-tuning is excluded for cost reasons [16].

### 2.4 Text-ID Hybrids and Gated Fusion
Hybrid models combine text and ID evidence. UniSRec learns universal text-based sequence representations and combines them with ID embeddings in its transductive setting [20]; VQ-Rec maps text embeddings to discrete codes to reduce text-ID coupling and improve transfer [15]. Gated multimodal units learn input-dependent weights for combining modalities [22], and Multi-gate Mixture-of-Experts uses learned gates to route among experts for different tasks [17]. These works show that adaptive fusion is a known idea. What they typically do not do is (i) condition fusion weights on **explicit evidence-availability features** for each candidate and (ii) train the model with **simulated missing evidence** so the gate learns routing under sparsity. This is the gap AFHE-Rec addresses; the thesis presents it as an empirical study of when such fusion helps, not as a new paradigm. (Details of [15], [20] must be re-verified during the literature review.)

### 2.5 Item Cold-Start
Item cold-start remains a bottleneck; surveys emphasize integrating side information such as text, metadata, and knowledge graphs [7]. Semantic evidence gives a non-zero signal even when interaction count is zero ($\text{interactions} = 0 \Rightarrow t_i \neq \mathbf{0}$) [9], [14]. DropoutNet trains with randomly dropped collaborative inputs so that the model learns to rely on content when preference data are missing [21]; AFHE-Rec adopts this principle for the gate. Industrial systems additionally handle new items by **exploration**: showing them to small audiences and learning from feedback, as in contextual-bandit approaches [28], and by multi-stage pipelines with separate candidate generation and ranking [27]. Exploration needs live feedback and is outside the scope of this offline thesis. Evaluation of content-based and hybrid methods in cold-start settings is discussed in [12].

### 2.6 Popularity Bias, Exposure Bias, and Evaluation Pitfalls
Surveys describe popularity, exposure, selection, and feedback-loop biases in recommender data [5], [23]. Observed interactions are *missing not at random*: users can only interact with what they are shown, so absence of interaction is not dislike [26]. Debiasing methods such as inverse propensity scoring [18] require propensity estimates that are unavailable here and may reduce accuracy by down-weighting popular items. Evaluation pitfalls are also well documented: sampled-negative metrics can be inconsistent with full-ranking metrics [24]; offline splits can leak future information [25]; and weak baselines or unequal tuning can inflate claimed progress [36], [37]. These findings shape the evaluation protocol in Sections 6 and 7.

### 2.7 Research Gap & Comparative Literature Analysis
Existing work provides strong specialized components for sequential modeling [2], [3], [4], graph collaborative filtering [8], text-based recommendation [14], [15], [16], [20], cold-start learning [21], and debiasing [5], [18]. Fusion in these systems is usually fixed (concatenation or addition) or conditioned on content only [20], [22]. The gap addressed here is **candidate-level, availability-aware routing among semantic, sequential, and collaborative evidence in sequential recommendation, trained with simulated missing evidence and evaluated segment by segment with non-inferiority testing for overall accuracy.**

| Paradigm / Model | Primary evidence | Sequential dynamics | Graph topology | Text metadata | Adaptive fusion | Low-interaction / cold-start strategy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| SASRec [2], BERT4Rec [3], GRU4Rec [19] | ID sequences | Yes | No | No | No (ID embeddings) | Sequence context only; novel items have no trained ID embedding |
| Mamba4Rec [4] | ID sequences | Yes (selective SSM [13]) | No | No | No | Efficient; same ID-sparsity weakness |
| LightGCN [8] | Interactions | No | Yes | No | No | Strong on head items; no embedding for items without edges |
| P5 [14], TALLRec [16] | Text / prompts | Partial | No | Yes (LLM) | No | Strong on cold items; high compute (fine-tuning / generation) |
| VQ-Rec [15], UniSRec [20] | Text (+ ID) | Yes | No | Yes (PLM) | Fixed text–ID combination; adaptors for transfer | Text provides cold-item signal; no availability-conditioned routing |
| DropoutNet [21] | Content + CF | No | No | Content features | No (dropout-trained) | Trains with missing CF input; not sequential, no learned per-candidate routing |
| Gated multimodal units [22] | Multimodal inputs | No | No | Varies | Content-conditioned gate | General fusion; no availability signals, not recommender-specific |
| MMoE [17] | Multi-task features | No | No | Varies | Task-level gating | Routes tasks, not evidence sources per candidate |
| Debiasing (IPS [18]) | Interactions + propensities | Varies | Varies | No | Static re-weighting | Down-weights popular items; may reduce accuracy; needs propensities |
| **AFHE-Rec (proposed)** | Semantic + sequential + collaborative | Yes (Mamba / replaceable) | Yes (LightGCN) | Yes (frozen PLM) | **Yes: candidate-level, availability-aware gate** | Simulated-cold training; text and sequence evidence compensate for sparse collaborative evidence |

---

## 3. Necessity and Significance of the Research

### 3.1 Scientific Significance
The thesis addresses a concrete methodological question: should heterogeneous evidence sources have fixed weights, or should their contribution adapt to the evidence available for each candidate? It tests this against strong controls (tuned fixed fusion and a hand-written rule based on item count) and analyzes whether the learned gate behaves systematically or collapses to constants. A well-documented negative or mixed result is a valid contribution.

### 3.2 Methodological Significance
Many recommendation papers are weakened by sampled metrics, weak or unequally tuned baselines, single runs, and claims such as "no drop in accuracy" without a test for it [24], [36], [37]. The thesis applies a pre-specified analysis plan: full-ranking evaluation, five seeds, paired bootstrap intervals, multiple-comparison correction, and a non-inferiority test for overall accuracy (Section 7.14).

### 3.3 Practical Significance
In e-commerce, new and long-tail products usually have complete text metadata (titles, categories, attributes) even when they have no interaction history [7]. A model that uses this metadata and knows when to trust it could rank relevant new items better without hand-crafted boosting rules. Production systems pair content-based retrieval and ranking with exploration [27], [28]; this thesis studies the content-and-sequence part in an offline, reproducible setting [12].

### 3.4 Organizational and Economic Significance
Better ranking of relevant low-interaction and new items can improve catalog coverage and discoverability, which matters for long-tail inventory, while non-inferiority testing guards against harming overall recommendation accuracy [5], [7]. These benefits are *potential* and are not measured here; business outcomes require online evaluation.

---

## 4. Research Objectives and Aspects of Innovation

### 4.1 Main Objective
To design and experimentally evaluate AFHE-Rec, an availability-aware adaptive fusion framework that integrates semantic, sequential, and collaborative evidence to improve offline ranking quality for low-interaction and cold-start items in sequential recommendation, while preserving overall ranking accuracy within a pre-specified non-inferiority margin.

### 4.2 Specific Objectives
1. Build a sequential backbone (Mamba, with SASRec/GRU4Rec comparators) that handles items without trained ID embeddings [2], [4], [13], [19].
2. Extract frozen semantic item representations from text metadata with a pretrained encoder [9], [31].
3. Build a LightGCN collaborative branch on the training graph only [8].
4. Project heterogeneous representations into a unit-normalized fusion space with PCA-initialized (fit on training items) projections [9], [15].
5. Implement a candidate-level availability-aware gate with evidence-availability features $c_{u,i}$ [17], [22].
6. Train with simulated-cold masking, auxiliary branch losses, edge dropout, and stratified negative sampling [11], [21].
7. Evaluate on Head, Mid, Tail, Few-shot, and Cold segments defined from training counts only [7].
8. Test pre-specified hypotheses: improvement on sparse segments and non-inferiority on overall NDCG@10 (Section 7.14).
9. Analyze gate behavior across item interaction-density levels and test whether it learns more than a count-based rule (Section 7.15).
10. Run ablations isolating each design choice (Section 7.16) and report computational cost.
11. *(Optional)* Test transfer of the locked configuration to a second Amazon category.

### 4.3 Aspects of Innovation
- **Innovation 1 — Availability-aware candidate-level gating:** instead of fixed weighting or concatenation, AFHE-Rec learns $g_{u,i} = [g_L, g_M, g_G]$ per candidate from explicit evidence-availability features, extending adaptive gating [17], [22] to routing among evidence sources for sparse items.
- **Innovation 2 — Simulated-cold gate training:** random masking of collaborative and ID evidence during training, with matching availability features, teaches the gate to route around missing evidence, which held-out cold items alone cannot do because they never appear in training [21].
- **Innovation 3 — Unified fusion space with score-level gating:** branch relevance scores are computed in a shared unit-normalized space with PCA-initialized projections and fused at the score level, preserving user–item matching [9], [15].
- **Innovation 4 — Rigorous segment-wise evaluation:** pre-specified endpoints, non-inferiority testing, gate diagnostics, and baselines that include a hand-written count rule.

The thesis explicitly presents the work as an **incremental, empirical study** that combines known components in a new, carefully evaluated way.

---

## 5. Research Questions / Hypotheses

### 5.1 Main Research Question
Can availability-aware adaptive fusion of semantic, sequential, and collaborative evidence improve ranking quality for low-interaction and new items while preserving overall recommendation accuracy?

### 5.2 Secondary Research Questions
- **RQ1:** Does adding semantic evidence to a Mamba sequential model [4], [9] improve quality, especially on sparse items?
- **RQ2:** Does the LightGCN collaborative branch [8] provide complementary gains beyond semantic and sequential evidence?
- **RQ3:** Does candidate-level adaptive fusion outperform (a) tuned global fixed-weight fusion and (b) a hand-written count-based rule?
- **RQ4:** Are relative gains larger for low-interaction and cold-start items than for head items [7]?
- **RQ5:** Does the gate shift weight toward semantic evidence as item interactions decrease, and does it use information beyond item counts?
- **RQ6:** Can overall ranking accuracy ($NDCG@10$) be preserved within a pre-specified margin [5]?
- **RQ7:** *(Optional)* Does the configuration locked on the primary domain transfer to a second domain without retuning?

### 5.3 Hypotheses
Each hypothesis has a falsifiable criterion; null results will be reported.

- **H1:** A Mamba model with semantic input outperforms the ID-only Mamba on the Sparse aggregate (Tail ∪ Few ∪ Cold) [4], [9].
- **H2:** AFHE-Rec outperforms the best single-branch model and the best tuned fixed-weight fusion on the Sparse aggregate.
- **H3:** AFHE-Rec outperforms the count-based rule gate on the Sparse aggregate. *If not, the gate is reduced to a hand-made rule and this is reported as a finding.*
- **H4:** Relative gains over the best baseline are larger on Cold and Few segments than on Head [7].
- **H5:** The semantic gate weight decreases with training item count (negative Spearman correlation with a confidence interval excluding zero), and the mean collaborative weight on cold items is at most 0.05 [7], [9].
- **H6:** The content-aware gate outperforms the count-only gate, i.e., the gate learns more than item popularity.
- **H7:** AFHE-Rec is non-inferior to the best baseline on overall $NDCG@10$ within margin $\delta$ (Section 7.14).
- **H8:** *(Optional)* The locked configuration retains its advantage on a second domain.

---

## 6. Data and Experimental Protocol

### 6.1 Dataset
Primary dataset: Amazon Electronics reviews [32], [33], used as implicit-feedback interaction logs ordered by timestamp. The exact dataset version, filtering rules (including any k-core filtering), and number of users and items removed will be reported. Optional second domain: Amazon Books.

### 6.2 Preliminary Dataset Statistics
Statistics from the first data-processing run:

| Quantity | Value |
| :--- | :--- |
| Users | 19,990 |
| Items | 12,233 |
| Training interactions | 118,948 (about 5.95 per user, about 9.7 per item) |
| Matrix density | about 0.05% |
| Training users | 19,989 |
| Validation targets | 19,103 users |
| Test targets | 19,990 users |
| Held-out cold items | 611 |

The data are very sparse, so results will be noisy; seed variance and confidence intervals are mandatory.

### 6.3 Item Segmentation
Segments are defined from **training interaction counts only** ($n_i$), with thresholds written explicitly in the thesis ($T_{head}, T_{mid}, T_{few}$) so no test information leaks into segment membership. Cold = no training interactions.

| Segment | Items | Share of items | Test targets | Share of targets | Targets per item |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Head | 69 | 0.6% | 1,437 | 7.2% | ~20.8 |
| Mid | 941 | 7.7% | 4,242 | 21.2% | ~4.5 |
| Tail | 5,489 | 44.9% | 6,561 | 32.8% | ~1.2 |
| Few-shot | 5,026 | 41.1% | 6,444 | 32.2% | ~1.3 |
| Cold | 708 | 5.8% | 1,306 | 6.5% | ~1.8 |

Notes: (i) The long-tail structure is extreme: Tail and Few-shot together are about 86% of the catalog. (ii) Head contains only 69 distinct items, so head metrics are noisy and always reported with confidence intervals. (iii) Tail and Few-shot are similar in size and targets per item; if the thresholds cannot justify distinct segments they will be merged. (iv) The Cold segment (708 items) includes the 611 deliberately held-out items plus items that have no training interactions for other reasons (to be verified in the implementation). (v) The **Sparse aggregate** used in primary endpoints is Tail ∪ Few ∪ Cold (14,311 test targets, 71.6%).

### 6.4 Splits and Cold-Start Simulation
- Per-user chronological leave-one-out: last interaction = test, second-to-last = validation, the rest = training. Users with too little history have no validation target.
- All interactions of held-out cold items are removed from the training graph, ID-embedding training, and validation. Cold items may appear as test targets and inside input histories, where they are represented by text evidence only.
- A **separate set of validation-cold items**, disjoint from test-cold items, is held out so that cold-related hyperparameters (for example the masking probability) are tuned without touching test items.
- Item-count features, popularity statistics, PCA, and the graph use training data only.
- Sensitivity analysis: a global temporal split to check for future-information leakage from per-user leave-one-out [25].

### 6.5 Text Metadata
Item text is built from title, brand, category path, and description only. Review text, "also bought/also viewed" fields, and any field derived from other users' behavior are excluded to prevent collaborative information leaking into the "semantic" branch. Text coverage (share of items with each field) and length distribution are reported, together with the exact input template.

---

## 7. Core Methodology & Architectural Framework

### 7.1 Design Principles
1. **Evidence, not boosting:** non-collaborative evidence may compete fairly; no item is promoted by manual rules.
2. **Match users to items:** every branch must measure user–item compatibility, not just contribute a vector.
3. **Learn routing under missing evidence:** the model must see missing-evidence situations during training.
4. **Cheap per pair:** gating and scoring must be inexpensive enough for full-catalog ranking.
5. **Falsifiable:** each design choice is testable by ablation.

### 7.2 Notation and Task Formulation
Let $\mathcal{U}$ be users, $\mathcal{I}$ items, and $S_u = (i_1, \dots, i_L)$ the chronologically ordered history of user $u$. The task is next-item prediction: rank all items for the next interaction of $u$. Training counts are $n_i$ (item) and $n_u$ (user), $L_u = |S_u|$, and $x_i$ is the item's text. All counts come from the training set.

### 7.3 Semantic Evidence Branch
A frozen sentence encoder (default: a small model such as MiniLM, 384-d [31]; a larger 768-d encoder as an optional comparison) produces $t_i = \text{Encoder}(x_i)$ offline. A linear projection $P_L$, initialized from PCA fitted on **training-item embeddings only** and then fine-tuned, maps to the fusion space: $\tilde{t}_i = P_L(t_i) \in \mathbb{R}^{d_f}$, and $\hat{t}_i = \tilde{t}_i / \lVert \tilde{t}_i \rVert$. Items without training interactions still receive $\hat{t}_i$.

### 7.4 Sequential Evidence Branch
Each history item $j$ is embedded as

$$a_j = m^{M}_j \, e_j + \tilde{t}_j$$

where $e_j$ is a learned ID embedding and $m^{M}_j = \mathbb{1}[n_j \geq 1]$ is an availability mask, so cold items are represented by text alone (an "ID-only" input is an ablation). A Mamba encoder [4], [13] maps $(a_1,\dots,a_L)$ to the user state $h_u \in \mathbb{R}^{d_f}$ (last hidden state). The encoder is replaceable (SASRec [2], GRU4Rec [19]) to test whether results depend on Mamba. The ID-based sequential relevance is $s_M(u,i) = \tau_M \langle \hat{h}_u, \hat{e}_i \rangle \cdot m^{M}_i$, following the usual dot-product scoring of sequence models [2], [4].

### 7.5 Collaborative Evidence Branch
LightGCN [8] is run on the bipartite **training** graph, giving user and item embeddings $g_u, g_i$; projections $P_G^u, P_G^i$ map them to unit-norm $\hat{g}_u, \hat{g}_i \in \mathbb{R}^{d_f}$. The collaborative relevance is $s_G(u,i) = \tau_G \langle \hat{g}_u, \hat{g}_i \rangle \cdot m^{G}_i$ with $m^{G}_i = \mathbb{1}[n_i \geq 1]$. For items with no edges, $s_G = 0$ and the mask is exposed to the gate through $c_{u,i}$ (a learned "missing" signal, not an ambiguous zero vector). During training, **edge dropout** is applied to the graph to reduce the mismatch between training edges (visible in the graph) and test targets (absent from it).

### 7.6 Shared Fusion Space and Projections
All branch representations are projected to $\mathbb{R}^{d_f}$ and **unit-normalized** so that scores reflect direction, not scale, and are comparable across branches; each branch has a learnable temperature $\tau_k$. The semantic branch matches the user state to the text space through a user adapter: $s_L(u,i) = \tau_L \langle \hat{p}_u, \hat{t}_i \rangle$ with $\hat{p}_u = \text{norm}(W_L h_u)$. Candidate values of $d_f$ are $\{64, 128\}$ (256 only if resources allow).

### 7.7 Evidence-Availability Features
The gate receives explicit availability signals:

$$c_{u,i} = [\log(1+n_i),\; \log(1+n_u),\; \log(1+L_u),\; I_{cold},\; q_i]$$

where $I_{cold} = \mathbb{1}[n_i = 0]$ and $q_i = \log(1 + \text{token count of } x_i)$ is a **text-quality feature**, so the gate can lower the semantic weight when item text is short or missing. Under simulated-cold training (Section 7.9), $n_i$ and $I_{cold}$ are modified consistently with the masking.

### 7.8 Adaptive Fusion Operational Core
**Gate.** A 2-layer MLP with softmax produces weights:

$$[g_L, g_M, g_G] = \text{Softmax}\left(\text{MLP}_g\left([\,c_{u,i} \parallel \text{sg}(s_L) \parallel \text{sg}(s_M) \parallel \text{sg}(s_G) \parallel \psi_i \parallel \psi_u\,]\right)\right)$$

Here $\psi_i = W_\psi \hat{t}_i$ and $\psi_u = W'_\psi \hat{h}_u$ are low-dimensional (for example 16-d) content summaries, and $\text{sg}$ is stop-gradient so the gate cannot game the branch scores. Two gate variants are compared: **count-only** (only $c_{u,i}$) and **content-aware** (full input), which tests whether the gate learns more than a function of item popularity. An optional weight floor $\epsilon$ prevents any branch weight from reaching exactly zero.

**Fused score.**

$$\boxed{s(u,i) = g_L\, s_L(u,i) + g_M\, s_M(u,i) + g_G\, s_G(u,i)}$$

This is equivalent to scoring $\hat{h}$-compatible fused item evidence; it keeps an explicit user–item matching term in every branch. The original proposal's representation-level formulation $z_F = g_L \hat{z}_L + g_M \hat{z}_M + g_G \hat{z}_G$ followed by $\text{MLP}_s(z_F)$ is retained as an **ablation** (Section 7.16), because summing a user vector with item vectors gives the scorer no direct matching term.

$$\boxed{\text{relevant cold item} \rightarrow \text{can compete}} \quad \neq \quad \boxed{\text{cold item} \rightarrow \text{forced recommendation}}$$

### 7.9 Training Objective and Simulated-Cold Training
- **Main loss:** sampled-softmax cross-entropy over the fused score $s(u,i)$, one positive and $N$ negatives per training prefix.
- **Negative sampling:** a mixture of uniform and popularity-stratified negatives (mixture ratio tuned on validation), so tail items are neither never-negatives nor always-negatives [11].
- **Auxiliary branch losses:** $\lambda_a \sum_k \mathcal{L}(s_k)$ so every branch is individually competent before it is weighted.
- **Simulated-cold masking:** with probability $p_c$ per training item occurrence (positives and negatives), the ID and graph evidence of the item are masked ($m^M = m^G = 0$) and its features are set to $n_i := 0$, $I_{cold} := 1$. A similar $p_h$ is applied to history items. This is essential because the held-out cold items never appear in training, so without masking the cold flag would be constant during training [21].
- **Gate regularization:** optional entropy term $\lambda_H$ (tuned in $\{0, 0.01, 0.05\}$) and the weight floor $\epsilon$ to prevent collapse; collapse diagnostics are reported either way.
- **Training hygiene:** early stopping on validation NDCG@10 (warm validation) with $p_c$ tuned on validation-cold items; identical tuning budget for every model.

### 7.10 Candidate Generation and Ranking Pipeline
In the experiments, AFHE-Rec **ranks the entire catalog** (12,233 items), which is feasible because the gate and scores are lightweight. The pipeline below shows how it fits a production-style system [27]:

```
Large Item Catalog
        │
        ▼
Candidate Generation   (collaborative/ANN channel + semantic ANN channel
        │               + freshness quota — a CF-only channel would never retrieve cold items)
        ▼
Candidate Pool C(u)
        │
        ├── Semantic embedding of item text (frozen PLM) [9]
        ├── Mamba user state from recent history [4]
        └── LightGCN embeddings (masked if item has no edges) [8]
                 │
                 ▼
        Availability-aware Adaptive Gate (AFHE-Rec) [17], [22]
                 │
                 ▼
        Fused score s(u,i)
                 │
                 ▼
        Top-K Recommendation
```

### 7.11 Baselines
All models receive the same tuning budget and search space size [36], [37].

| Group | Baselines |
| :--- | :--- |
| Non-personalized | Popularity (most frequent training items) |
| ID-only sequential | GRU4Rec [19], SASRec [2], Mamba4Rec [4] |
| Graph | LightGCN [8] |
| Content-only | Text-embedding sequence model (no ID) |
| Fusion controls | Concatenation fusion; **tuned global fixed-weight fusion** |
| Rule-based gate | $g_L = \sigma(a - b \log(1+n_i))$ with two parameters tuned on validation (a hand-written count rule) |
| Published hybrid (optional) | UniSRec-style text+ID model [20] |

### 7.12 Evaluation Protocol
- **Full ranking** over all catalog items (no sampled negatives) [24]; items in the user's training history are excluded from the candidate list.
- Segment metrics are computed over test targets belonging to a segment, with ranks computed against the full catalog so segments are comparable.
- Five random seeds; fixed saved splits; all hyperparameters chosen on validation only.
- Sensitivity checks: temporal split [25]; alternative segment thresholds.

### 7.13 Evaluation Metrics
- **Overall ranking quality:** $NDCG@10$, $NDCG@20$, $Recall@10$, $Recall@20$, $MRR$. With one target per user, $HR@K$ equals $Recall@K$, so only one is reported [12].
- **Sparse and tail quality:** the same metrics on Tail, Few-shot, and the Sparse aggregate [5].
- **Cold-start quality:** $NDCG@10_{Cold}$, $Recall@10_{Cold}$ [7].
- **Exposure and concentration:** Average Recommendation Popularity ($ARP@K$), Catalog Coverage ($Coverage@K$), exposure share of each segment in top-$K$ lists, and the Gini index of item exposure [5], [6]. These are always read **together with** NDCG, because they can be improved by recommending irrelevant items.
- **Efficiency:** training time per epoch, parameters, GPU memory, and inference time per 1,000 user–item pairs and per user for full ranking.

### 7.14 Statistical Analysis Plan
Primary endpoints (pre-specified before final experiments):

| ID | Endpoint | Test |
| :--- | :--- | :--- |
| P1 | $NDCG@10$ on the Sparse aggregate, AFHE-Rec vs. best baseline | Paired bootstrap superiority |
| P2 | $NDCG@10$ on Cold, AFHE-Rec vs. best baseline | Paired bootstrap superiority |
| P3 | Overall $NDCG@10$, AFHE-Rec vs. best baseline | Non-inferiority within margin $\delta$ |
| P4 | Spearman correlation between $\log(1+n_i)$ and $g_L$ | Bootstrap CI |

- **Paired bootstrap** over users (10,000 resamples) on per-user metrics averaged over seeds [34]; seed-to-seed standard deviation is reported separately.
- **Non-inferiority / equivalence:** "preserving accuracy" is claimed only if the lower confidence bound of the relative difference lies above $-\delta$ (one-sided test; TOST if two-sided equivalence is wanted) [30]. The margin $\delta$ is fixed **before** experiments from a power analysis on baseline seed variance (candidate range 1–2% relative).
- **Multiple comparisons:** Holm correction across P1–P3 [35]; all other analyses are labeled exploratory.
- Effect sizes and confidence intervals are reported with every comparison; Head results always carry confidence intervals (69 items).

### 7.15 Gate Analysis
Gate weights $g_L, g_M, g_G$ are evaluated per segment (Head, Mid, Tail, Few-shot, Cold) and as functions of $\log(1+n_i)$, user history length, and text quality [7], [17]. Reported diagnostics: mean and variance of weights per segment, normalized entropy of the gate distribution (collapse check), between-segment effect size, the count-only vs. content-aware comparison (H6), and the comparison with the rule-based gate (H3). A plot of mean gate weight vs. item count is the central figure.

### 7.16 Ablation Study

| ID | Variant | Question answered |
| :--- | :--- | :--- |
| A0 | Full AFHE-Rec | Reference |
| A1 | Count-only gate | Does the gate learn more than popularity? |
| A2 | No simulated-cold masking | Is masking necessary? |
| A3 | No auxiliary branch losses | Do untrained branches hurt the gate? |
| A4 | No semantic branch | Value of text evidence |
| A5 | No graph branch | Value of collaborative evidence |
| A6 | ID-only sequence input | Value of text inside the sequence encoder |
| A7 | Representation-level fusion with $\text{MLP}_s$ (original design) | Score-level vs. representation-level fusion |
| A8 | Fixed global weights | Value of adaptivity |
| A9 | Rule-based gate | Learned gate vs. hand-written rule |
| A10 | SASRec or GRU4Rec encoder | Dependence on Mamba |
| A11 | No edge dropout | Train–test mismatch of collaborative evidence |
| A12 | No text-quality feature | Value of $q_i$ |
| A13 | $d_f \in \{64, 128\}$ | Projection fidelity |

### 7.17 Revisions to the Original Architecture

| # | Original design | Weakness | Revised design |
| :-- | :--- | :--- | :--- |
| 1 | Weighted sum of $z_L(i)$, $z_M(u)$, $z_G(u,i)$ then $\text{MLP}_s$ | Summing a user-only vector with item vectors gives no direct user–item matching; $g_M z_M(u)$ is identical for all candidates of a user | Score-level gated mixture of per-branch relevance scores; original kept as ablation A7 |
| 2 | Cold flag in gate input | Held-out cold items never appear in training, so the flag is constant during training | Simulated-cold masking with consistent features |
| 3 | Gate sees embeddings and counts | May reduce to a function of popularity | Count-only vs. content-aware gate; rule-based baseline; text-quality feature |
| 4 | Zero vector for missing graph evidence | Ambiguous with a real vector | Mask plus availability signal to the gate |
| 5 | Graph embeddings used as-is | Training edges visible in the graph but test targets are not (train–test mismatch) | Edge dropout; validation monitoring |
| 6 | Sequence of IDs | Cold items in histories have untrained IDs | ID + text input with availability mask |
| 7 | Negative sampling "stratified" only | Underspecified | Mixture of uniform and stratified negatives, tuned |
| 8 | Branches trained only through the fused score | Gate may weight undertrained branches | Auxiliary branch losses |
| 9 | Mamba fixed | Short histories limit its benefit | Encoder-agnostic design with SASRec/GRU4Rec comparison |
| 10 | $d_f \in \{64,128,256\}$ | Hardware limits | $\{64,128\}$; PCA fit on training items only |
| 11 | $HR@10$ and $Recall@10$ both reported | Identical with one target per user | Report one; add NDCG@20, MRR, exposure share, Gini |
| 12 | "No significant drop" | Non-significance is not evidence of equivalence | Non-inferiority test with a pre-specified margin |

---

## 8. Implementation Strategy & Methodological Safeguards

### 8.1 Leakage Controls
- Segments, counts, PCA, popularity statistics, and the graph are computed from training data only.
- Text excludes review-derived and behavior-derived fields (Section 6.5).
- Held-out cold-item interactions never enter the graph, ID training, or validation.
- Validation-cold items are disjoint from test-cold items.
- A temporal-split sensitivity check addresses per-user leave-one-out leakage [25].

### 8.2 Projection Fidelity Safeguard
To avoid information loss when projecting high-dimensional representations (for example $384 \rightarrow 128$ or $768 \rightarrow 128$), $P_L$ is initialized with PCA fitted on training-item embeddings and then fine-tuned; $d_f \in \{64, 128\}$ are compared (ablation A13). This preserves the semantic structure of the frozen encoder [9].

### 8.3 Gate Collapse Safeguards
Branch dropout and simulated-cold masking, auxiliary branch losses, optional entropy term and weight floor, count-only and rule-based controls, and collapse diagnostics (normalized entropy, between-segment variance) are used. If the gate does not outperform the rule baseline, this is reported as a finding.

### 8.4 Handling Popularity Bias
Popular items are **not** penalized by default. Adaptive fusion re-balances opportunity by letting non-collaborative evidence compete during scoring [5], [6]; this differs from inverse-propensity methods that down-weight popular items [18]. Because observed data are shaped by platform exposure [23], [26], improvements in exposure metrics are interpreted only alongside ranking quality, never as proof of better preference modeling. A popularity baseline is always reported: if it is surprisingly strong, this signals strong exposure bias in the data.

### 8.5 Reproducibility
Fixed seeds (five per model), saved splits, versioned configuration files, logged library versions and checkpoints, and public code. Negative and mixed results are reported.

### 8.6 Computational Plan and Resources
Available resources are a workstation with an i7-5820K, 32 GB RAM, and a GTX 950 (2 GB), plus free Colab sessions. Plan: precompute text embeddings once on Colab and cache them; use a small encoder and $d_f \leq 128$; keep batch sizes small; checkpoint frequently because free sessions are limited. Official Mamba CUDA kernels may not run on the local GPU; a pure-PyTorch implementation (adequate for histories of a few dozen items) or Colab is used instead. Full-catalog ranking is performed in user batches. Training time, memory, and latency are reported (Section 7.13).

### 8.7 Scope & Resource Planning
- **Essential scope:** data pipeline and segments; popularity, ID-only sequential, LightGCN, content-only, fixed-fusion and rule-based baselines; AFHE-Rec with Mamba, frozen text embeddings, LightGCN, simulated-cold training, and the availability-aware gate; Amazon Electronics experiments; primary endpoints P1–P4; gate analysis; Threats to Validity.
- **Secondary scope (if time allows):** ablations A1–A13 beyond the core set, temporal-split sensitivity, UniSRec-style baseline, projection-dimension comparison, Amazon Books transfer.
- **Excluded:** end-to-end LLM fine-tuning [16], causal and propensity-based debiasing [18], online A/B testing, exploration-based exposure [28], diversity/novelty/serendipity metrics, seller-side fairness.

### 8.8 Threats to Validity
| Type | Threat | Handling |
| :--- | :--- | :--- |
| Construct | Observed interactions reflect platform exposure and review behavior, not true preference; absence of interaction is not dislike [23], [26] | State as a limitation; claim "observed future interactions" only |
| Construct | Offline metrics and exposure statistics are not real visibility or business value | Report exposure metrics only with NDCG; online testing is future work |
| Simulation | Held-out cold items are artificially cold; real new items also lack exposure and may have poor text | Describe the difference; report text-quality analysis |
| Internal | Leakage through segments, PCA, text fields, or graph | Safeguards in 8.1 |
| Internal | Unfair tuning or weak baselines [36], [37] | Equal budgets; rule and fixed-fusion controls |
| Internal | Gate collapse or dependence on item count | Diagnostics and controls (7.15, 8.3) |
| Internal | Train–test mismatch of collaborative evidence | Edge dropout; ablation A11 |
| External | One text-rich dataset family; small scale; short histories | State limits; optional second domain |
| Statistical | Small segments (Head has 69 items), seed variance, multiple comparisons | Confidence intervals, five seeds, Holm correction, pre-specified endpoints |
| Statistical | Non-significance mistaken for equivalence | Non-inferiority test with margin |

### 8.9 Risk Register

| Risk | Likelihood | Mitigation |
| :--- | :--- | :--- |
| Gate collapses to constant weights | Medium | Branch masking, auxiliary losses, entropy term; report honestly |
| Gate no better than count rule | Medium | Report as a finding; focus analysis on where fusion helps |
| Mamba gives no gain on short histories | High | Encoder-agnostic design; SASRec comparison |
| Graph branch adds little | Medium | Incremental build; report ablation |
| Not enough time | Medium | Strict essential scope (Section 8.7) |
| Compute limits (2 GB GPU, Colab limits) | High | Cached embeddings, small dimensions, checkpoints |

### 8.10 Ethical Considerations
The study uses a public, anonymized dataset; no new personal data are collected. Promoting items on the basis of text alone could favor low-quality or misleading listings, and ranking changes can affect seller and user outcomes; these points are discussed as limitations of the approach.

---

## 9. Definition of Key Terms
- **Recommender System:** an algorithmic system that generates ranked lists of candidate items based on predicted user preference [1].
- **Sequential Recommendation:** modeling temporal dependencies in a user's ordered actions to predict the next item [2], [3], [10].
- **Item Cold-Start:** the situation in which an item has no (or almost no) interaction history; in this thesis, an item with zero training interactions.
- **Long-Tail / Head:** items with few vs. many interactions; segments are defined from training counts (Section 6.3).
- **Popularity Bias / Exposure Bias:** systematic favoring of popular items, and the dependence of observed interactions on what the platform displayed [5], [23].
- **Evidence Availability:** how much trustworthy information exists for an item or user from each source (interactions, text, history length).
- **Fusion Space:** the common latent space $\mathbb{R}^{d_f}$ in which semantic, sequential, and collaborative representations are aligned [9], [15].
- **Gate:** a small learned network that outputs per-candidate weights over evidence sources [17], [22].
- **Simulated-Cold Training:** randomly masking an item's collaborative and ID evidence during training so the model learns to rely on remaining evidence [21].
- **Full-Ranking Evaluation:** ranking each target against all catalog items rather than a sample [24].
- **Non-Inferiority / Equivalence Test:** a statistical test showing a new method is not worse than a baseline by more than a margin [30].

---

## 10. Research Stages and Timeline

The timeline is compressed to **8 weeks**; scope was reduced accordingly (Section 8.7).

| Week | Main activities | Deliverables |
| :--- | :--- | :--- |
| 1 | Finalize protocol: segment thresholds from training counts, splits, validation-cold set, leakage checks, text template; popularity and fixed baselines; power analysis for margin $\delta$ [12] | Cleaned data, saved splits, segment definitions, pre-specified analysis plan |
| 2 | Precompute frozen text embeddings (Colab) [31]; GRU4Rec/SASRec baseline; content-only model | Cached embeddings; ID-only and content-only baselines |
| 3 | Mamba model with text input; fixed-fusion and rule-based baselines | Sequential + semantic baselines and fusion controls |
| 4 | LightGCN branch with edge dropout; projection layers; availability-aware gate; simulated-cold training | Complete AFHE-Rec prototype |
| 5 | Main experiments with five seeds; core ablations (A1, A2, A4–A9) | Main results tables |
| 6 | Gate analysis, statistical tests (bootstrap, Holm, non-inferiority), efficiency measurements | Gate figures, primary endpoint results |
| 7 | Thesis writing: methods, results, threats to validity; optional extras (temporal split, Books) | Draft thesis |
| 8 | Revision, buffer, final formatting | Completed Master's thesis |

---

## 11. References
[1] Ricci, F., Rokach, L., & Shapira, B. (Eds.) (2022). *Recommender Systems Handbook* (3rd ed.). Springer.
[2] Kang, W.-C., & McAuley, J. (2018). Self-Attentive Sequential Recommendation. ICDM.
[3] Sun, F., et al. (2019). BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer. CIKM.
[4] Liu, C., et al. (2024). Mamba4Rec: Towards Efficient Sequential Recommendation with Selective State Space Models. arXiv:2403.03900.
[5] Klimashevskaia, A., et al. (2024). A Survey on Popularity Bias in Recommender Systems. User Modeling and User-Adapted Interaction (UMUAI).
[6] † Wu, J., et al. (2024). Popularity-aware Sequential Recommendation with User Desire. Expert Systems with Applications.
[7] † Glisovic, N., et al. (2025). Item Cold Start in E-Commerce Recommender Systems: A Survey. IEEE Access.
[8] He, X., et al. (2020). LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR.
[9] Wu, L., et al. (2024). A Survey on Large Language Models for Recommendation. World Wide Web.
[10] Fang, H., et al. (2020). Deep Learning for Sequential Recommendation: Algorithms, Influential Factors, and Evaluations. ACM Transactions on Information Systems, 39(1). *(Replaces the unspecified survey cited in the earlier version.)*
[11] † Ma, H., et al. (2026). Negative Sampling in Recommendation: A Survey and Future Directions. ACM TOIS.
[12] † Elahi, A., & Zirak, A. (2024). Online and Offline Evaluations of CF and Content-Based Systems. arXiv:2411.01354.
[13] Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces. arXiv:2312.00752.
[14] Geng, S., et al. (2022). Recommendation as Language Processing (RLP): A Unified Pretrain, Personalized Prompt & Predict Paradigm (P5). RecSys.
[15] Hou, Y., et al. (2023). Learning Vector-Quantized Item Representation for Transferable Sequential Recommenders (VQ-Rec). The Web Conference (WWW). *(Venue corrected from "PLDI/RecSys".)*
[16] Bao, K., et al. (2023). TALLRec: An Effective and Efficient Tuning Framework to Align Large Language Model with Recommendation. RecSys.
[17] Ma, J., et al. (2018). Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts. KDD.
[18] Schnabel, T., et al. (2016). Recommendations as Treatments: Debiasing Learning and Evaluation. ICML.
[19] Hidasi, B., et al. (2016). Session-based Recommendations with Recurrent Neural Networks. ICLR.
[20] Hou, Y., et al. (2022). Towards Universal Sequence Representation Learning for Recommender Systems (UniSRec). KDD.
[21] Volkovs, M., Yu, G., & Poutanen, T. (2017). DropoutNet: Addressing Cold Start in Recommender Systems. NeurIPS.
[22] Arevalo, J., et al. (2017). Gated Multimodal Units for Information Fusion. arXiv:1702.01992.
[23] Chen, J., et al. (2023). Bias and Debias in Recommender System: A Survey and Future Directions. ACM TOIS, 41(3).
[24] Krichene, W., & Rendle, S. (2020). On Sampled Metrics for Item Recommendation. KDD.
[25] Ji, Y., et al. (2023). A Critical Study on Data Leakage in Recommender System Offline Evaluation. ACM TOIS.
[26] Steck, H. (2010). Training and Testing of Recommender Systems on Data Missing Not at Random. KDD.
[27] Covington, P., Adams, J., & Sargin, E. (2016). Deep Neural Networks for YouTube Recommendations. RecSys.
[28] Li, L., et al. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW.
[29] Yuan, Z., et al. (2023). Where to Go Next for Recommender Systems? ID- vs. Modality-based Recommender Models Revisited. SIGIR.
[30] Schuirmann, D. J. (1987). A Comparison of the Two One-Sided Tests Procedure and the Power Approach for Assessing the Equivalence of Average Bioavailability. Journal of Pharmacokinetics and Biopharmaceutics.
[31] Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
[32] Ni, J., Li, J., & McAuley, J. (2019). Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects. EMNLP.
[33] Hou, Y., et al. (2024). Bridging Language and Items for Retrieval and Recommendation (Amazon Reviews 2023). arXiv:2403.03952.
[34] Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
[35] Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics.
[36] Rendle, S., et al. (2020). Neural Collaborative Filtering vs. Matrix Factorization Revisited. RecSys.
[37] Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches. RecSys.

*† Verify authors, venue, and year before submission. Removed from the earlier version: the self-reference "[1] Master Proposal Source Document" and the uncited "CauseRec" table entry.*

---

## 12. Appendices

### Appendix A — AFHE-Rec Architectural Diagram

```
  Item metadata x_i        User history S_u          Training graph G (train edges only)
        │                        │                              │
        ▼                        ▼                              ▼
  Frozen PLM [9],[31]     Mamba encoder [4]            LightGCN [8]  (edge dropout)
        │ t_i                    │  input a_j = m_j·e_j + t~_j     │ g_u , g_i
        ▼                        ▼                              ▼
  P_L (PCA-init, train)    h_u in R^{d_f}              P_G^u , P_G^i
        │                        │                              │
        ▼                        ▼                              ▼
  t^_i (unit norm)         h^_u , e^_i (unit norm)      g^_u , g^_i (unit norm)
        │                        │                              │
        ▼                        ▼                              ▼
  s_L = tau_L<p^_u, t^_i>   s_M = tau_M<h^_u, e^_i>·m^M    s_G = tau_G<g^_u, g^_i>·m^G
        └────────────────────────┼──────────────────────────────┘
                                 │
        Evidence-availability features c(u,i) = [log(1+n_i), log(1+n_u),
                                 log(1+L_u), I_cold, q_i]   (+ sg(s_L,s_M,s_G), psi_i, psi_u)
                                 │
                                 ▼
                    ┌─────────────────────────────┐
                    │  Adaptive Gate [17],[22]    │
                    │  2-layer MLP + Softmax      │
                    └──────────────┬──────────────┘
                                   │  g_L , g_M , g_G
                                   ▼
                  ┌────────────────────────────────────────┐
                  │  s(u,i) = g_L s_L + g_M s_M + g_G s_G   │
                  └────────────────┬───────────────────────┘
                                   ▼
                                Top-K List

  Training only:  simulated-cold masking (m^M = m^G = 0, n_i := 0, I_cold := 1),
                  auxiliary branch losses, edge dropout, mixed negative sampling.
```

### Appendix B — Hyperparameter Search Space and Compute Budget

| Component | Search space |
| :--- | :--- |
| Fusion dimension $d_f$ | {64, 128} |
| Text encoder | Small (384-d) default; 768-d optional |
| Learning rate, weight decay, dropout | Small grid, equal budget for all models |
| Simulated-cold probability $p_c$ (items) and $p_h$ (history) | {0.1, 0.2, 0.3}, tuned on validation-cold items |
| Edge dropout | {0.1, 0.2, 0.3} |
| Auxiliary weight $\lambda_a$ | {0.1, 0.3, 1.0} |
| Entropy weight $\lambda_H$ | {0, 0.01, 0.05} |
| Gate weight floor $\epsilon$ | {0, 0.02} |
| Negatives per positive $N$; uniform/stratified mix | Small grid |
| Seeds | 5 per model for final runs |

Budget rule: every model, including baselines, gets the same number of tuning trials.

### Appendix C — Pre-Specified Analysis Checklist
- [ ] Segment thresholds fixed from training counts and written down
- [ ] Margin $\delta$ fixed from a power analysis before main experiments
- [ ] Primary endpoints P1–P4 and Holm correction recorded
- [ ] Validation-cold items disjoint from test-cold items
- [ ] Text template and excluded fields documented
- [ ] Baselines tuned with equal budgets
- [ ] Splits and seeds saved
- [ ] Negative and mixed results reported

### Appendix D — Mathematical Formulation Summary
- Semantic: $t_i = \text{Encoder}(x_i)$ [9], [31]; $\hat{t}_i = \text{norm}(P_L(t_i))$
- Sequential: $a_j = m^M_j e_j + \tilde{t}_j$; $h_u = \text{Mamba}(a_1, \dots, a_L)$ [4], [13]
- Collaborative: $(g_u, g_i) = \text{LightGCN}(G_{train})$ [8]; $m^G_i = \mathbb{1}[n_i \geq 1]$
- Branch scores: $s_L = \tau_L \langle \hat{p}_u, \hat{t}_i \rangle$, $\; s_M = \tau_M \langle \hat{h}_u, \hat{e}_i \rangle m^M_i$, $\; s_G = \tau_G \langle \hat{g}_u, \hat{g}_i \rangle m^G_i$
- Availability features: $c_{u,i} = [\log(1+n_i), \log(1+n_u), \log(1+L_u), I_{cold}, q_i]$
- Gate: $[g_L, g_M, g_G] = \text{Softmax}(\text{MLP}_g([c_{u,i} \parallel \text{sg}(s_L, s_M, s_G) \parallel \psi_i \parallel \psi_u]))$
- Fused score: $s(u,i) = \sum_{k \in \{L,M,G\}} g_k \, s_k(u,i)$
- Loss: $\mathcal{L} = \mathcal{L}_{softmax}(s) + \lambda_a \sum_k \mathcal{L}_{softmax}(s_k) - \lambda_H \, \overline{H(g)}$

### Appendix E — Logic Flow

$$\boxed{\text{Uneven Evidence Availability Across Items [5], [7]}}$$
$$\downarrow$$
$$\boxed{\text{Project Heterogeneous Representations into a Common Unit-Normalized Space [9]}}$$
$$\downarrow$$
$$\boxed{\text{Compute Branch Relevance Scores and Evidence-Availability Features } c_{u,i} \text{ [7]}}$$
$$\downarrow$$
$$\boxed{\text{Train with Simulated Missing Evidence [21]}}$$
$$\downarrow$$
$$\boxed{\text{Candidate-Level Adaptive Gate (AFHE-Rec) [17], [22]}}$$
$$\downarrow$$
$$\boxed{\text{Semantic/Sequential Evidence Compensates for Sparse Collaborative Evidence [7], [9]}}$$
$$\downarrow$$
$$\boxed{\text{Better Ranking of Sparse Items with Non-Inferior Overall Accuracy, Tested Statistically [30]}}$$

### Appendix F — Summary of Revisions Relative to the Original Proposal

| Area | Original | Refined |
| :--- | :--- | :--- |
| Framing | New paradigm; "visibility"; "user desire" | Empirical study; ranking quality on sparse items; observed interactions only |
| Architecture | Representation-level weighted sum + MLP | Score-level gated mixture (original as ablation A7) |
| Gate training | Held-out cold items only | Simulated-cold masking, auxiliary losses, edge dropout |
| Gate controls | None | Count-only gate, rule-based gate, fixed-weight fusion, collapse diagnostics |
| Hypotheses | Mostly directional | Falsifiable criteria, null-result commitments |
| Accuracy preservation | "No significant drop" | Non-inferiority test with pre-specified margin |
| Evaluation | Metrics list; Mann-Whitney U | Full ranking, paired bootstrap, Holm correction, five seeds, exposure metrics, temporal sensitivity |
| Data | Not described | Section 6: dataset, statistics, segments, splits, text rules |
| Literature | VQ-Rec grouped under LLM methods; gaps in numbering | Hybrid/gated, cold-start, bias, and evaluation-pitfall subsections; corrected table |
| Validity | Not discussed | Threats to Validity and Risk Register |
| Scope and time | 5 months, two domains | 8 weeks, one core domain, optional second |
| References | Self-reference [1]; wrong venues | Corrected and extended; unverified items marked † |
