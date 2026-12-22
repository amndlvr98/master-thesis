"""The hypotheses H1-H23 of thesis 5.3. Each computable one is a small function of the evidence; the others are listed with the reason they need more data."""
import numpy as np
from ..constants import BRANCHES, COLLABORATIVE
from .inference import align, kendall_tau

NOT_COMPUTED = (("H9", "The locked configuration keeps its advantage on data sets it was not tuned on", "needs the other data sets: run `python -m afhe synthesis`"),
                ("H13", "Soft hits and judged relevance of recommended-but-unlogged sparse items", "extended: needs item categories and relevance judgements"),
                ("H21", "Ensemble headroom (seed ensemble, model average, stacked ensemble)", "extended: needs stored scores"))


def _fmt(r):
    return f"{r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"


def _all_better(results):
    """True when every interval lies above 0; None when a run was missing (results is None or has holes)."""
    return None if results is None or any(r is None for r in results) else all(r["ci_lo"] > 0 for r in results)


def _evidence(results):
    return None if results is None or any(r is None for r in results) else "; ".join(_fmt(r) for r in results)


def _pair(ev, a, b, metric):
    x, y = ev.metric(a, metric), ev.metric(b, metric)
    return None if x is None or y is None else align(x, y)


def _hit_array(ev, name, k=50):
    r = ev.ranks(name)
    return None if r is None else (r[1] < k).astype(np.float64)


def _expert_hits(ev, name, k=50):
    """[experts][seeds, users] top-k hits of every single expert; the collaborative expert has no evidence for a cold target."""
    out = []
    for e in BRANCHES:
        r = ev.ranks(name, f"@{e}")
        if r is None:
            return None
        hit = (r[1] < k).astype(np.float64)
        out.append(hit * (~ev.cold_target) if e == COLLABORATIVE else hit)
    return out


def shapley(values, universe, empty):
    """Shapley values of the experts in `universe` from the value of every subset (frozenset -> value); `empty` = value of the empty set."""
    from itertools import permutations
    out = {k: 0.0 for k in universe}
    perms = list(permutations(universe))
    for order in perms:
        seen = frozenset()
        for k in order:
            out[k] += (values[seen | {k}] - (values[seen] if seen else empty)) / len(perms)
            seen = seen | {k}
    return out


LATTICES = {   # expert subsets -> the variant that trains exactly those experts (letters as in model.branches)
    "afhe": {"L": "e7_only_semantic", "M": "e7_only_sequential", "G": "e7_only_graph", "LM": "e3_no_graph", "LG": "e2_no_sequential", "MG": "e1_no_semantic", "LMG": "afhe"},
    "concat": {"L": "f1_concat_only_text", "M": "f1_concat_only_seq", "G": "f1_concat_only_graph", "LM": "f1_concat_no_graph", "LG": "f1_concat_no_seq", "MG": "f1_concat_no_text", "LMG": "concat_fusion"},
}


def evaluate(ev, t, ref, models, dominance_rows):
    """-> [(id, statement, verdict, evidence)] sorted by number. `ref` = strongest baselines (P1 ...), `models`/`dominance_rows` from descriptive.dominance."""
    S, p = ev.cfg.stats, ev.data.p
    out, best = [], ref.get("P1")

    def add(hid, text, ok, evidence=None):
        out.append((hid, text, "inconclusive (runs missing)" if ok is None else ("supported" if ok else "not supported"), evidence))

    def endpoint(name):
        return next((x for x in t.tests if x["endpoint"] == name), None)

    # ---- H1: text beats ID-only on Sparse for every encoder that was run (GRU, SASRec; Mamba is an extended encoder)
    pairs = [t.vs_each(a, [b], "recall@50", ["sparse"]) for a, b in (("sasrec_text", "sasrec"), ("gru4rec_text", "gru4rec"))]
    both = None if any(x is None for x in pairs) else [x[0] for x in pairs]
    add("H1", "Text input beats ID-only input on the Sparse aggregate for the GRU and SASRec encoders (the Mamba encoder is not run)", _all_better(both), _evidence(both))
    # ---- H2: the full model is at least as good as without the leak-free graph expert
    margins = []
    if ev.has("afhe", "e3_no_graph"):
        for metric, segment in (("ndcg@10", "all"), ("recall@50", "sparse")):
            margins.append(t.unstored(ev.metric("afhe", metric), ev.metric("e3_no_graph", metric), segment, "ni"))
    add("H2", "With the leak-free collaborative expert the full model is at least as good as without it (non-inferior) on overall NDCG@10 and on Sparse Recall@50",
        all(r["p"] < t.alpha for r in margins) if len(margins) == 2 and None not in margins else None, "; ".join(f"rel {r['estimate']:+.2%} lower bound {r['ci_lo']:+.2%}" for r in margins if r) or None)
    # ---- H3-H6
    pools = [t.vs_each("afhe", ["g1_unmasked"], metric, ["cold"]) for metric in ("recall@50", "cold:recall@20")]
    both = None if any(x is None for x in pools) else [x[0] for x in pools]
    add("H3", "The availability-masked renormalised gate beats the unmasked gate on Cold, in both ranking pools", _all_better(both), _evidence(both))
    for hid, text, others, metric, segments in (
            ("H4", "The item-blocked cross-fitted gate beats the in-sample gate and the random-masking gate on Cold and Few-shot", ["g5_insample_gate", "g6_random_mask"], "recall@50", ["cold", "few"]),
            ("H5", "Hierarchical shrinkage beats ID-only and the hard switch on Few-shot and Tail", ["r1_id_only", "r2_hard_switch"], "recall@50", ["few", "tail"]),
            ("H6", "The learned content-aware gate beats the count-rule gate and the count-only learned gate on Sparse Recall@50", ["g3_rule_gate", "g2_count_gate"], "recall@50", ["sparse"])):
        results = t.vs_each("afhe", others, metric, segments)
        add(hid, text, _all_better(results), _evidence(results))
    # ---- H7: routing regret (P4) and agreement of the gate weights with "which expert is best"
    p4 = endpoint("P4")
    auc = {m: ev.db.scalar("SELECT AVG(auc) FROM routing WHERE data_id=? AND model=?", (ev.data.id, m)) for m in ("afhe", S.rule_gate)} if ev.db.scalar("SELECT COUNT(*) FROM routing") else {}
    agree = None if not auc or None in auc.values() else auc["afhe"] > max(0.5, auc[S.rule_gate])
    add("H7", "Routing regret is lower for the learned gate than for the rule gate, and the gate weights agree with 'which expert is best' more often than chance and than the rule",
        None if p4 is None else (p4["verdict"] == "superior" and agree is not False),
        (f"{_fmt(p4)}, p_holm {p4['p_holm']:.3f}" if p4 else "") + (f"; agreement AUC learned {auc['afhe']:.3f} vs rule {auc[S.rule_gate]:.3f}" if agree is not None else "; agreement AUC not computed (python -m afhe analyze)"))
    # ---- H8
    p1, p3 = endpoint("P1"), [x for x in t.tests if x["endpoint"] == "P3"]
    add("H8", "At gamma* AFHE-Rec improves Sparse Recall@50 over the strongest baseline given the same prior while overall and warm-macro NDCG@10 stay non-inferior (P1 + P3)",
        None if p1 is None or len(p3) < 2 else (p1["verdict"] == "superior" and all(x["verdict"] == "non-inferior" for x in p3)),
        p1 and f"P1 {_fmt(p1)}; P3 " + ", ".join(f"{x['segment']} {x['estimate']:+.2%}" for x in p3))
    # ---- H10: Pareto dominance
    title = "AFHE-Rec is not Pareto-dominated by any baseline and dominates concatenation fusion F0 and F4"
    if "afhe" in models and len(models) > 1:
        beaten_by = [a for a, b, *_, dom in dominance_rows if b == "afhe" and dom]
        wins = [any((a, b) == ("afhe", f) and dom for a, b, *_, dom in dominance_rows) for f in ("concat_fusion", "f4_concat_avail") if f in models]
        add("H10", title, not beaten_by and all(wins), f"dominated by: {', '.join(beaten_by) or 'none'}")
    else:
        add("H10", title, None)
    # ---- H11: the Sparse advantage under popularity-debiased metrics is at least as large as under raw Recall@50
    title = "The Sparse advantage over the strongest baseline is at least as large under popularity-debiased metrics (stratified recall; SNIPS, rho = 0.5 and 1) as under raw Recall@50"
    pair = _pair(ev, "afhe", best, "recall@50") if best and ev.has("afhe") else None
    if pair:
        a, b, m = pair[0], pair[1], ev.masks["sparse"]
        gain = lambda w: float((a[:, m] * w).mean() / max(float((b[:, m] * w).mean()), 1e-12) - 1)
        raw = gain(np.ones(int(m.sum())))
        cells, details = [], [f"raw {raw:+.1%}"]
        for rho in S.debias_rho:
            w = np.maximum(p.counts[ev.target[m]], 1).astype(np.float64) ** -rho
            cells.append(gain(w) >= raw)
            details.append(f"SNIPS rho {rho}: {gain(w):+.1%}")
        strata = [float(a[:, ev.masks[s]].mean() / max(float(b[:, ev.masks[s]].mean()), 1e-12) - 1) for s in ("tail", "few", "cold") if ev.masks[s].any()]
        cells.append(float(np.mean(strata)) >= raw)
        details.append(f"stratified (Tail, Few, Cold macro): {float(np.mean(strata)):+.1%}")
        for rho in S.debias_rho:
            w = np.maximum(p.counts[ev.target], 1).astype(np.float64) ** -rho
            t.compare(f"D:snips{rho}", "descriptive", "afhe", best, "recall@50", "all", weight=w * len(w) / w.sum())
        add("H11", title, all(cells), "; ".join(details) + f" (vs {best})")
    else:
        add("H11", title, None)
    # ---- H12: unique hits on Sparse targets and the oracle union of the experts
    title = "On Sparse targets AFHE-Rec's unique-hit rate against the strongest baseline exceeds the baseline's against it, and the oracle union of the experts exceeds each expert alone"
    hits_a, hits_b, experts = _hit_array(ev, "afhe"), _hit_array(ev, best) if best else None, _expert_hits(ev, "afhe")
    if hits_a is not None and hits_b is not None and experts:
        a, b = align(hits_a, hits_b)
        unique = t.unstored(a * (1 - b), b * (1 - a), "sparse")
        union = np.maximum.reduce(experts)
        better = [t.unstored(union, e, "sparse") for e in experts]
        add("H12", title, unique["ci_lo"] > 0 and _all_better(better), f"unique-hit rate difference {_fmt(unique)} vs {best}; union minus expert: " + ", ".join(f"{k} {_fmt(r)}" for k, r in zip(BRANCHES, better)))
    else:
        add("H12", title, None)
    # ---- H14: data scale
    title = "The relative Sparse gain of adaptive fusion over the strongest concatenation model shrinks as the training fraction grows (25%, 50%, 100%) but stays positive at 100%"
    fr = [(25, "afhe_frac25", "concat_frac25"), (50, "afhe_frac50", "concat_frac50"), (100, "afhe", "concat_fusion")]
    if ev.has(*[v for _, a, b in fr for v in (a, b)]):
        gains = [float(ev.metric(a, "recall@50")[:, ev.masks["sparse"]].mean() / max(float(ev.metric(b, "recall@50")[:, ev.masks["sparse"]].mean()), 1e-12) - 1) for _, a, b in fr]
        add("H14", title, gains[0] >= gains[1] >= gains[2] > 0, "relative Sparse Recall@50 gain at 25 / 50 / 100% of the users: " + " / ".join(f"{g:+.1%}" for g in gains))
    else:
        add("H14", title, None)
    # ---- H15: 2x2 gate (fixed / learned) x training scores (in-sample / out-of-fold)
    title = "A learned gate beats global weights only under out-of-fold training: the gate-minus-global difference is larger out-of-fold than in-sample (Sparse Recall@50)"
    grid = ("afhe", "g5_insample_gate", "g4_fixed_weights", "g4_fixed_insample")
    if ev.has(*grid):
        a, b, c, d = (ev.metric(v, "recall@50") for v in grid)
        k = min(len(a), len(b), len(c), len(d))
        r = t.unstored(((a[:k] - c[:k]) - (b[:k] - d[:k])), np.zeros_like(a[:k]), "sparse")
        add("H15", title, r["ci_lo"] > 0, f"(out-of-fold gain of the learned gate) - (in-sample gain) {_fmt(r)}")
    else:
        add("H15", title, None)
    # ---- H16: availability information
    title = "Concatenation with availability flags and counts (F4) closes at least half of the Cold and Few-shot gap between plain concatenation (F0) and gated fusion"
    if ev.has("concat_fusion", "f4_concat_avail", "afhe"):
        closed = []
        for seg in ("cold", "few"):
            f0, f4, gated = (float(ev.metric(v, "recall@50")[:, ev.masks[seg]].mean()) for v in ("concat_fusion", "f4_concat_avail", "afhe"))
            closed.append((f4 - f0) / (gated - f0) if gated > f0 else float("nan"))
        add("H16", title, all(c >= 0.5 for c in closed) if not np.isnan(closed).any() else None, "share of the gap closed (Cold, Few): " + ", ".join(f"{c:.0%}" for c in closed))
    else:
        add("H16", title, None)
    # ---- H17: Shapley value of the collaborative expert in every fusion family with a complete expert-subset lattice
    title = "After the leak-free design the Shapley value of the collaborative expert is non-negative in every fusion family; families with a negative value are reported"
    shap, empty = {}, ev.scalar("prior", "sparse", "recall@50") or 0.0
    for family, lattice in LATTICES.items():
        if ev.has(*lattice.values()):
            vals = {frozenset(k): float(ev.metric(v, "recall@50")[:, ev.masks["sparse"]].mean()) for k, v in lattice.items()}
            shap[family] = shapley(vals, "LMG", empty)
    add("H17", title, None if not shap else all(s[COLLABORATIVE] >= 0 for s in shap.values()),
        "; ".join(f"{f}: " + ", ".join(f"{k} {v:+.4f}" for k, v in s.items()) for f, s in shap.items()) + " (Sparse Recall@50; empty set = prior alone)" if shap else None)
    # ---- H18: metric robustness over K x {NDCG, Recall, MPR}
    title = "The conclusions of P1 and P3 have the same sign in at least 80% of the cells of the grid K in {10, 20, 50, 100} x {NDCG, Recall, MPR}"
    if ev.has("afhe") and best and ref.get("P3"):
        cells = []
        n_items = p.n_items
        for k in (10, 20, 50, 100):
            for name in ("ndcg", "recall"):
                a, b = _pair(ev, "afhe", best, f"{name}@{k}")
                a3, b3 = _pair(ev, "afhe", ref["P3"], f"{name}@{k}")
                cells.append((float((a - b)[:, ev.masks["sparse"]].mean()) > 0, float(a3.mean() / max(float(b3.mean()), 1e-12) - 1) >= -t.delta))
        ra, rb, r3 = ev.ranks("afhe")[1], ev.ranks(best)[1], ev.ranks(ref["P3"])[1]
        sa, sb = align(ra, rb)
        s3a, s3b = align(ra, r3)
        sp = ev.masks["sparse"]
        cells.append((float(sa[:, sp].mean() / n_items) < float(sb[:, sp].mean() / n_items), float(s3a.mean() / n_items) <= float(s3b.mean() / n_items) * (1 + t.delta)))   # MPR: lower is better
        share = float(np.mean([x for c in cells for x in c]))
        add("H18", title, share >= 0.8, f"{share:.0%} of {2 * len(cells)} P1 / P3 cells agree with the primary conclusions (P1 vs {best}, P3 vs {ref['P3']})")
    else:
        add("H18", title, None)
    # ---- H19-H20, H22, H23: accuracy track
    pairs = [t.vs_each(a, [b], m, ["all"]) for a, b in (("sasrec_text", "sasrec"), ("gru4rec_text", "gru4rec")) for m in ("ndcg@10", "recall@20")]
    both = None if any(x is None for x in pairs) else [x[0] for x in pairs]
    add("H19", "Accuracy track: text-augmented sequential models beat their ID-only counterparts on overall NDCG@10 and Recall@20 (the thesis asks for two data sets; this database has one)", _all_better(both), _evidence(both))
    fusion = [v for v in S.acc_fusion if ev.has(v)]
    single = [v for v in S.acc_single if ev.has(v)]
    bf, bs = ev.strongest("ndcg@10", "all", fusion) if fusion else None, ev.strongest("ndcg@10", "all", single) if single else None
    r = t.vs_each(bf, [bs], "ndcg@10", ["all"]) if bf and bs else None
    add("H20", "Accuracy track: the best fusion or AFHE accuracy-only variant beats the best single-evidence model (ID sequential, text-only or graph) on overall NDCG@10", _all_better(r), (f"{bf} vs {bs}: " + (_evidence(r) or "")) if r else None)
    ranked = [v for v in dict.fromkeys(S.acc_baselines + ["afhe_acc"]) if ev.has(v) and len(ev.metric(v, "ndcg@10")) > 1]
    if len(ranked) > 2:
        k = min(len(ev.metric(v, "ndcg@10")) for v in ranked)
        per_seed = np.array([ev.metric(v, "ndcg@10")[:k].mean(1) for v in ranked])       # [models, seeds]
        taus = [kendall_tau(per_seed[:, i], per_seed[:, j]) for i in range(k) for j in range(i + 1, k)]
        add("H22", "Rank stability: the accuracy ranking of models is consistent across seeds (Kendall tau >= 0.6; across data sets: python -m afhe synthesis)", float(np.mean(taus)) >= 0.6,
            f"mean Kendall tau over {len(taus)} seed pairs and {len(ranked)} models: {np.mean(taus):.2f}")
    else:
        add("H22", "Rank stability: the accuracy ranking of models is consistent across seeds (Kendall tau >= 0.6)", None)
    title = "Price of the sparse-item mechanisms: overall NDCG@10 of the full AFHE-Rec at gamma* is within delta of the best non-collapsed accuracy-only model"
    alive = [v for v in dict.fromkeys(S.acc_fusion + ["afhe_acc"]) if ev.has(v) and (ev.scalar(v, "all", "coverage@10") or 0) >= 0.01 and (ev.scalar(v, "head", "share@10") or 1) <= 0.9]
    top = ev.strongest("ndcg@10", "all", alive) if alive and ev.has("afhe") else None
    row = t.compare("P23", "descriptive", "afhe", top, "ndcg@10", "all", "ni") if top else None
    add("H23", title, None if row is None else row["p"] < t.alpha, row and f"relative difference {row['estimate']:+.2%}, lower bound {row['ci_lo']:+.2%} vs {top} (collapsed models: coverage@10 < 1% or Head share > 90%, excluded)")
    out += [(hid, text, f"not computed ({why})", None) for hid, text, why in NOT_COMPUTED]
    return sorted(out, key=lambda h: int(h[0][1:]))
