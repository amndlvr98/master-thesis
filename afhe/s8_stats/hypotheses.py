"""The hypotheses H1-H23 of thesis 5.5. Each computable one is a small function of the evidence; the others are listed with the reason they need more data."""
import numpy as np
from .inference import align

NOT_COMPUTED = (("H9", "Transfer across data sets", "needs data sets B and C"), ("H13", "Soft hits (same category as the target)", "needs item categories"),
                ("H14", "Gains grow with training-data scale", "needs a data-fraction series"), ("H16", "Availability information explains the gain of the masked gate", "extended study F4 vs G1"),
                ("H17", "Expert contributions (Shapley lattice)", "extended study"), ("H21", "Seed ensembles", "needs stored scores"),
                ("H22", "Rank stability across seeds and data sets", "needs several data sets"), ("H23", "Accuracy gains grow with training-data scale", "needs a data-fraction series"))


def _fmt(r):
    return f"{r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"


def _all_better(results):
    """True when every interval lies above 0; None when a run was missing (results is None or has holes)."""
    return None if results is None or any(r is None for r in results) else all(r["ci_lo"] > 0 for r in results)


def _evidence(results):
    return None if results is None or any(r is None for r in results) else "; ".join(_fmt(r) for r in results)


def evaluate(ev, t, ref, models, dominance_rows):
    """-> [(id, statement, verdict, evidence)] sorted by number. `ref` = strongest baselines (P1 ...), `models`/`dominance_rows` from descriptive.dominance."""
    cfg, S = ev.cfg, ev.cfg.stats
    out = []

    def add(hid, text, ok, evidence=None):
        out.append((hid, text, "inconclusive (runs missing)" if ok is None else ("supported" if ok else "not supported"), evidence))

    def endpoint(name):
        return next((x for x in t.tests if x["endpoint"] == name), None)

    # ---- H1-H8: components of the proposed model
    pairs = [t.vs_each(a, [b], "recall@50", ["sparse"]) for a, b in (("sasrec_text", "sasrec"), ("gru4rec_text", "gru4rec"))]
    both = None if any(p is None for p in pairs) else [p[0] for p in pairs]
    add("H1", "Text input beats ID-only input on Sparse Recall@50 for both the SASRec and the GRU encoder", _all_better(both), _evidence(both))

    margins = []
    if ev.has("afhe", "e3_no_graph"):
        for metric, segment in (("ndcg@10", "all"), ("recall@50", "sparse")):
            margins.append(t.unstored(ev.metric("afhe", metric), ev.metric("e3_no_graph", metric), segment, "ni"))
    add("H2", "The leak-free graph expert does not hurt: AFHE is non-inferior to the model without it on overall NDCG@10 and Sparse Recall@50",
        all(r["p"] < t.alpha for r in margins) if len(margins) == 2 and None not in margins else None,
        "; ".join(f"rel {r['estimate']:+.2%} lower bound {r['ci_lo']:+.2%}" for r in margins if r) or None)

    pools = [t.vs_each("afhe", ["g1_unmasked"], metric, ["cold"]) for metric in ("recall@50", "cold:recall@20")]
    both = None if any(p is None for p in pools) else [p[0] for p in pools]
    add("H3", "The availability-masked gate beats the unmasked gate on Cold items in both ranking pools", _all_better(both), _evidence(both))

    for hid, text, others, metric, segments in (
            ("H4", "The cross-fitted gate beats the in-sample gate on Cold and Few-shot items", ["g5_insample_gate"], "recall@50", ["cold", "few"]),
            ("H5", "The shrinkage representation beats ID-only and the hard ID/content switch on Few-shot and Tail items", ["r1_id_only", "r2_hard_switch"], "recall@50", ["few", "tail"]),
            ("H6", "The learned content gate beats the count-rule gate and the count-only gate on Sparse Recall@50", ["g3_rule_gate", "g2_count_gate"], "recall@50", ["sparse"])):
        results = t.vs_each("afhe", others, metric, segments)
        add(hid, text, _all_better(results), _evidence(results))

    p4 = endpoint("P4")
    add("H7", "The learned gate has lower routing regret than the count-rule gate (P4)", None if p4 is None else p4["verdict"] == "superior",
        p4 and f"{_fmt(p4)}, p_holm {p4['p_holm']:.3f}")
    p1, p3 = endpoint("P1"), [x for x in t.tests if x["endpoint"] == "P3"]
    add("H8", "At gamma* AFHE raises Sparse Recall@50 over the strongest baseline AND stays non-inferior overall (P1 + P3)",
        None if p1 is None or len(p3) < 2 else (p1["verdict"] == "superior" and all(x["verdict"] == "non-inferior" for x in p3)),
        p1 and f"P1 {_fmt(p1)}; P3 " + ", ".join(f"{x['segment']} {x['estimate']:+.2%}" for x in p3))

    # ---- H10: Pareto dominance
    if "afhe" in models and len(models) > 1:
        beaten_by = [a for a, b, *_, dom in dominance_rows if b == "afhe" and dom]
        dominates_f0 = "concat_fusion" not in models or any((a, b) == ("afhe", "concat_fusion") and dom for a, b, *_, dom in dominance_rows)
        add("H10", "AFHE is not Pareto-dominated by any baseline and dominates concatenation fusion", not beaten_by and dominates_f0, f"dominated by: {', '.join(beaten_by) or 'none'}")
    else:
        add("H10", "AFHE is not Pareto-dominated by any baseline and dominates concatenation fusion", None)

    # ---- H11: popularity-debiased recall; H12: unique hits
    best = ref.get("P1")
    debiased = []
    for rho in S.debias_rho:
        w = np.maximum(ev.data.p.counts[ev.target], 1).astype(np.float64) ** -rho
        debiased.append(t.compare(f"D:snips{rho}", "descriptive", "afhe", best, "recall@50", "all", weight=w * len(w) / w.sum()) if ev.has("afhe") and best else None)
    add("H11", "The advantage over the strongest baseline survives popularity debiasing (weights n^-rho, rho = " + ", ".join(map(str, S.debias_rho)) + ")",
        _all_better(debiased), _evidence(debiased))
    title = "AFHE finds more hits (top-50) that the strongest baseline misses than the reverse"
    if ev.has("afhe") and best:
        a, b = align(ev.metric("afhe", "recall@50"), ev.metric(best, "recall@50"))      # hit indicators: a * (1 - b) = hit only by AFHE
        r = t.unstored(a * (1 - b), b * (1 - a), "all")
        add("H12", title, r["ci_lo"] > 0, f"unique-hit rate difference {_fmt(r)} vs {best}")
    else:
        add("H12", title, None)

    # ---- H15: 2x2 gate (fixed / learned) x training scores (in-sample / out-of-fold)
    title = "Out-of-fold training helps a learned gate more than a fixed-weight gate (interaction on Sparse Recall@50)"
    grid = ("afhe", "g5_insample_gate", "g4_fixed_weights", "g4_fixed_insample")
    if ev.has(*grid):
        a, b, c, d = (ev.metric(v, "recall@50") for v in grid)
        k = min(len(a), len(b), len(c), len(d))
        r = t.unstored(((a[:k] - b[:k]) - (c[:k] - d[:k])), np.zeros_like(a[:k]), "sparse")
        add("H15", title, r["ci_lo"] > 0, f"interaction {_fmt(r)}")
    else:
        add("H15", title, None)

    # ---- H18: sign of the Sparse advantage over every cut-off and both metrics
    title = "The Sparse advantage keeps its sign for every cut-off K and for NDCG and Recall"
    if ev.has("afhe") and best:
        signs = []
        for k in cfg.eval.ks:
            for name in ("ndcg", "recall"):
                a, b = align(ev.metric("afhe", f"{name}@{k}"), ev.metric(best, f"{name}@{k}"))
                signs.append(float((a - b)[:, ev.masks["sparse"]].mean()) > 0)
        add("H18", title, all(signs), f"{sum(signs)} of {len(signs)} cells positive vs {best}")
    else:
        add("H18", title, None)

    # ---- H19-H20: accuracy track
    for hid, text, model, other in (("H19", "Accuracy track: text input raises overall NDCG@10 of SASRec", "sasrec_text", "sasrec"),
                                    ("H20", "Accuracy track: the collaborative expert raises overall NDCG@10 of the accuracy-only model", "afhe_acc", "acc_no_graph")):
        results = t.vs_each(model, [other], "ndcg@10", ["all"])
        add(hid, text, _all_better(results), _evidence(results))
    out += [(hid, text, f"not computed ({why})", None) for hid, text, why in NOT_COMPUTED]
    return sorted(out, key=lambda h: int(h[0][1:]))
