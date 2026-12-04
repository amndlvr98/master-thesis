# Discussion and Limitations

## 6.1 Interpretation
TODO: what the gate learned; where semantic evidence helps and where it does not; why head items are not harmed (or are); role of collaborative dropout.

## 6.2 Limitations (keep and complete)
- Single domain (Amazon Electronics) with a user-subsampled dataset ({{n}} users); results may not transfer.
- Sampled evaluation with uniform negatives favours popularity; mitigated by a full-ranking check on a user subset.
- Item text quality varies; frozen general-purpose encoder, no domain adaptation.
- Cold items are simulated by holding out existing items, not by real launch dates; no temporal split.
- Graph branch is trained on edges that are also training positives (memorisation risk), mitigated by collaborative dropout and early stopping.
- Deviations from the proposal (pair term, scaling) change the architecture; ablation `afhe_literal` quantifies the effect.
- Pure-PyTorch Mamba is slower than optimised kernels; absolute times are not comparable to the literature.
- Few seeds ({{3}}); statistical power on small segments (cold n={{n}}) is limited.

## 6.3 Threats to validity
Internal: hyper-parameters tuned on validation of one seed; baseline tuning budget equal? ({{state}}). External: one dataset. Construct: visibility proxies (tail share, Gini) are not user utility.

## 6.4 Future work
Online/temporal evaluation, additional domains, LLM-based item text enrichment, learned availability signals, calibration of the gate.
