# Results
> Every number comes from a generated table. Describe, then interpret in Ch. 6.

## 5.1 Main results (sampled evaluation)
<!-- include: generated/summary.md -->
TODO: baselines vs AFHE-Rec overall and per segment (head/mid/tail/few/cold).

## 5.2 Full-ranking robustness check
<!-- include: generated/summary_full.md -->
TODO: do model rankings agree with 5.1?

## 5.3 Per-segment gains with confidence intervals (RQ4 / H3)
<!-- include: generated/ci.md -->
TODO: relative gain of adaptive vs fixed fusion per segment.

## 5.4 Ablations (RQ1, RQ2, RQ3, design checks)
<!-- include: generated/compare_mamba_vs_afhe_LM_fixed.md -->
<!-- include: generated/compare_afhe_LM_fixed_vs_afhe_LMG_fixed.md -->
<!-- include: generated/compare_afhe_LMG_fixed_vs_afhe_LMG_adaptive.md -->
TODO: H1, H2; pair term (afhe_literal), availability features (afhe_noavail), equal-weight sum (afhe_LMG_equal).

## 5.5 Gate behaviour (RQ5 / H4 / H6)
<!-- include: generated/gate_afhe_LMG_adaptive_s1.md -->
![Mean gate weights per item segment](figures/gate_afhe_LMG_adaptive_s1.png)
<!-- include: generated/gatecf_afhe_LMG_adaptive_s1.md -->
TODO: does $g_L$ increase and $g_G$ decrease towards cold items? Does the counterfactual test confirm the gate uses availability?

## 5.6 Accuracy versus visibility (RQ6 / H5)
<!-- include: generated/cidiff_mamba_vs_afhe_LMG_adaptive.md -->
<!-- include: generated/tradeoff.md -->
![Accuracy vs tail exposure](figures/tradeoff.png)
TODO: non-inferiority verdict; effect of collaborative dropout.

## 5.7 Efficiency
<!-- include: generated/efficiency.md -->

## 5.8 Hypothesis summary
| H | Supported? | Evidence (table/figure) |
|---|---|---|
| H1 | {{yes/no/partly}} | 5.4 |
| H2 | | 5.4 |
| H3 | | 5.3 |
| H4 | | 5.5 |
| H5 | | 5.6 |
| H6 | | 5.5 |
| H7 | {{optional}} | |
