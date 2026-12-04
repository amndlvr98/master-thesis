# Introduction

## Motivation
Recommender systems rank a large catalog for each user [1]. Interaction data is highly uneven: few popular items receive most interactions while many items have few or none, which produces long-tail and popularity concentration effects [5]. Newly added items additionally suffer from item cold-start [7]. Popularity is not undesirable per se; the concern is when systems systematically limit the visibility of other relevant items [5], [6]. This thesis therefore does not penalize popular items. It asks whether a model can **keep overall accuracy while giving low-interaction and new items a fair chance** through better use of the evidence available for them.

## Evidence imbalance
For a popular item, interactions give a strong graph signal [8]; for a low-interaction or new item the graph signal is weak or absent [7], yet title, category, brand and description are available [9], [14]. Hence *low interaction does not imply low information*. In sequential recommendation, the user's recent trajectory adds a third source [2]-[4]. We distinguish **semantic**, **sequential** and **collaborative** evidence, whose reliability differs per candidate item.

## Problem statement
Can adaptive, candidate-level fusion of heterogeneous evidence enhance the visibility and recommendation quality of low-interaction and new items in sequential recommendation without sacrificing overall accuracy?

## Research questions and hypotheses
| ID | Question | Hypothesis |
|---|---|---|
| RQ1 | Does semantic evidence improve a Mamba sequential model? | H1: Mamba + semantic > Mamba, especially on low-interaction items |
| RQ2 | Does collaborative (LightGCN) evidence add complementary gains? | H2: multi-evidence fusion > single-evidence models |
| RQ3 | Does candidate-level adaptive fusion beat tuned global fixed-weight fusion? | H2 (cont.) |
| RQ4 | Are gains larger on sparse segments than on head items? | H3 |
| RQ5 | Does the gate shift weight to semantic evidence as interactions decrease? | H4, H6 |
| RQ6 | Is overall NDCG@10 preserved? | H5 (non-inferiority, margin {{0.005}}) |
| RQ7 (optional) | Does it transfer to a second domain? | H7 |

## Contributions
1. AFHE-Rec: a candidate-level adaptive gate over semantic, sequential and collaborative evidence using explicit availability features.
2. An evaluation protocol with true cold items, five item-frequency segments, visibility metrics and non-inferiority testing.
3. An empirical study with ablations, gate analyses (incl. a counterfactual test) and cost measurements. TODO(adjust to actual findings)

## Outline
Chapter 2 related work, 3 method, 4 experimental setup, 5 results, 6 discussion and limitations, 7 conclusion.
