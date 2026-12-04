# Related Work

## 2.1 Sequential recommendation
SASRec applies self-attention to user histories [2]; BERT4Rec uses bidirectional masked modelling [3]; Mamba4Rec brings selective state-space models [13] with linear-time sequence modelling to recommendation [4]. Surveys: [10]. These models rely mainly on item-ID embeddings, so unseen items cannot be represented.

## 2.2 Graph collaborative filtering
LightGCN propagates linear embeddings over the user-item graph [8]; it is strong on well-connected items and weak on cold or tail items.

## 2.3 Language models and semantic evidence
Pretrained language models give item representations from text [9], [14]; VQ-Rec [15] and TALLRec [16] use text/LLMs for transferable or fine-tuned recommendation. We use a **frozen** encoder offline to keep cost low; end-to-end LLM tuning is out of scope.

## 2.4 Item cold-start
Surveys stress side information for new items [7]; evaluation of content-based and hybrid systems in cold-start settings is discussed in [12].

## 2.5 Popularity bias and long-tail exposure
Surveys and methods [5], [6]; propensity-based debiasing [18] re-weights data and may reduce accuracy. Our approach does not down-weight popular items.

## 2.6 Gating and mixture-of-experts
MMoE learns task-specific gates over shared experts [17]. We use gating differently: per *candidate*, to weight **evidence sources** according to availability.

## 2.7 Positioning
| Paradigm | Sequential | Graph | Semantic | Adaptive fusion | Cold/low-interaction strategy |
|---|---|---|---|---|---|
| SASRec/BERT4Rec [2],[3] | yes | no | no | no | ID-only, fails on new items |
| Mamba4Rec [4] | yes | no | no | no | ID-only |
| LightGCN [8] | no | yes | no | no | weak on cold/tail |
| LLM/text-based [15],[16] | partial | no | yes | no | strong cold-start, costly |
| MMoE [17] | no | no | varies | task-level | not candidate-level |
| Debiasing [18] | varies | varies | no | static re-weighting | may hurt accuracy |
| **AFHE-Rec (ours)** | yes | yes | yes | candidate-level | evidence-compensatory routing |

TODO: add 1-2 recent hybrid/cold-start works found during the literature search and verify all citations (Ch. 8).
