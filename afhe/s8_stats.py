"""STAGE 8  STATS  (thesis 7.15, 7.18-7.19)   inference on seed-level, per-user metrics read from the database
Two-level bootstrap (`stats.bootstrap` resamples): the seeds are resampled with replacement, then the users; segment endpoints resample ITEM CLUSTERS (all users
whose target is the same item) because targets on one item are not independent. Paired: every model sees the same resamples. The strongest baseline of every
endpoint is chosen on VALIDATION among all plain baselines and their +P / +C / +B views; the proposed model is evaluated at its validation-chosen gamma*.
  P1  Sparse Recall@50                       afhe > strongest baseline            superiority     \\
  P2  Cold Recall@20 in the cold-only pool   afhe > strongest baseline            superiority      } Holm over P1, P2, P4
  P4  routing regret on Sparse targets       learned gate < count-rule gate       superiority     /
  P3  overall NDCG@10 and warm-macro NDCG@10 afhe >= strongest baseline * (1 - d) non-inferiority, intersection-union (both at alpha, no correction)
  ACC1-3  accuracy track: afhe_acc vs the strongest baseline (overall NDCG@10, vs SASRec, Recall@10), Holm
  H1-H23  hypotheses (computed ones from the same arrays; the rest are listed with the reason they need other data), ablation deltas: exploratory, Benjamini-Hochberg
Also stored: pairwise Pareto dominance on (overall NDCG@10, Sparse Recall@50) (`dominance`), warm-up curves / history-length strata (`strata`)."""
import json
import time
import numpy as np
from .config import fingerprint
from .constants import BRANCHES
from .data import load_data
from .db import from_blob
from .metrics import macro_weights, per_user, segment_masks
from .progress import fmt_time
from .s4_models import BIN_EDGES


# ---------------------------------------------------------------- pure statistics
def holm(ps):
    """Holm step-down adjusted p-values (same order as the input)."""
    order, m = np.argsort(ps), len(ps)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def bh(ps):
    """Benjamini-Hochberg adjusted p-values (same order as the input)."""
    order, m = np.argsort(ps), len(ps)
    adj, run = np.empty(m), 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        run = min(run, ps[i] * m / (rank + 1))
        adj[i] = run
    return adj.tolist()


def boot_stat(arrays, cluster, B, rng):
    """Two-level bootstrap means of paired arrays [S seeds, n users]: seeds resampled, then clusters (cluster id per user; None = every user is a cluster).
    Ratio-of-sums per resample, so a resample with more users of the same cluster weighs more. -> one [B] array per input."""
    S, n = arrays[0].shape
    cid = np.arange(n) if cluster is None else np.unique(cluster, return_inverse=True)[1]
    C = int(cid.max()) + 1
    cnt = np.bincount(cid, minlength=C).astype(np.float64)
    sums = [np.stack([np.bincount(cid, weights=a[s], minlength=C) for s in range(S)]) for a in arrays]
    out, step = [[] for _ in arrays], max(1, int(2e6 // C))
    for s0 in range(0, B, step):
        b = min(step, B - s0)
        W = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(b)]) / S
        ci, row = rng.integers(0, C, (b, C)), np.arange(b)[:, None]
        den = cnt[ci].sum(1)
        for o, sm in zip(out, sums):
            o.append((W @ sm)[row, ci].sum(1) / den)
    return [np.concatenate(o) for o in out]


def superiority(a, b, cluster, B, rng, alpha):
    d = a - b
    (bd,) = boot_stat([d], cluster, B, rng)
    lo, hi = np.percentile(bd, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p, p_hi = (1 + (bd <= 0).sum()) / (B + 1), (1 + (bd >= 0).sum()) / (B + 1)
    return {"estimate": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p": float(p), "p2": float(min(1.0, 2 * min(p, p_hi))), "n": d.shape[1]}


def noninferiority(a, b, cluster, B, rng, delta, alpha):
    """H0: mean(a)/mean(b) - 1 <= -delta.  ci_lo = one-sided (1-alpha) lower bound of the relative difference."""
    ma, mb = boot_stat([a, b], cluster, B, rng)
    rel = ma / np.where(mb == 0, np.nan, mb) - 1
    return {"estimate": float(a.mean() / b.mean() - 1), "ci_lo": float(np.nanpercentile(rel, 100 * alpha)), "ci_hi": float(np.nanpercentile(rel, 100 * (1 - alpha))),
            "p": float((1 + (rel <= -delta).sum()) / (B + 1)), "p2": None, "n": a.shape[1]}


def align(a, b):
    """Seed axes of two arrays: equal | one run (a deterministic model) broadcast | the common first seeds."""
    if len(a) == len(b):
        return a, b
    if len(b) == 1:
        return a, np.repeat(b, len(a), 0)
    if len(a) == 1:
        return np.repeat(a, len(b), 0), b
    k = min(len(a), len(b))
    return a[:k], b[:k]


# ---------------------------------------------------------------- data access
def view(name):
    """'sasrec+P' -> ('sasrec', '_p'): a baseline with its prior / cold-offset / count-penalty item term (s6_eval views)."""
    v, _, k = name.partition("+")
    return v, (f"_{k.lower()}" if k else "")


def load_ranks(db, name, data_id, split="test", tag=""):
    v, sfx = view(name)
    rows = db.all("SELECT k.idx, k.ranks FROM runs r JOIN ranks k ON k.run_id = r.id WHERE r.kind='final' AND r.status='done' AND r.data_id=? AND r.variant=? "
                  "AND k.split=? ORDER BY r.seed", (data_id, v, f"{split}{sfx}{tag}"))
    if not rows:
        return None
    idx = from_blob(rows[0]["idx"])
    assert all((from_blob(r["idx"]) == idx).all() for r in rows), f"{name}: seeds were evaluated on different test users"
    return idx, np.stack([from_blob(r["ranks"]) for r in rows]).astype(np.float64)


def val_score(db, name, data_id, metric, segment):
    """Mean over seeds of a VALIDATION metric of a model or view ('cold:recall@20' = cold-only pool); None when missing."""
    v, sfx = view(name)
    cold = metric.startswith("cold:")
    x = db.scalar("SELECT AVG(m.value) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.kind='final' AND r.status='done' AND r.data_id=? "
                  "AND m.split=? AND m.segment=? AND m.metric=?", (v, data_id, f"val{sfx}{'_coldpool' if cold else ''}", segment, metric[5:] if cold else metric))
    return x


def _verdict_two_sided(lo, hi):
    return "better" if lo > 0 else "worse" if hi < 0 else "similar"


def run(cfg, db, log, force=False):
    t0, data, S = time.time(), load_data(db, cfg), cfg.stats
    rng, B, alpha, delta = np.random.default_rng(cfg.seed), S.bootstrap, S.alpha, S.delta_rel
    p = data.p
    cache, shared, acache = {}, {}, {}

    def ranks(name, tag=""):
        if (name, tag) not in cache:
            cache[(name, tag)] = load_ranks(db, name, data.id, "test", tag)
            r = cache[(name, tag)]
            if r is not None:
                shared.setdefault("idx", r[0])
                assert (r[0] == shared["idx"]).all(), "variants were evaluated on different test users; re-run eval"
        return cache[(name, tag)]

    def A(name, metric):
        """[S, n] per-seed per-user metric ('cold:recall@20' = rank inside the cold-only pool)."""
        if (name, metric) not in acache:
            cold = metric.startswith("cold:")
            r = ranks(name, "@cold" if cold else "")
            acache[(name, metric)] = None if r is None else np.stack([per_user(x, metric[5:] if cold else metric) for x in r[1]])
        return acache[(name, metric)]

    have = lambda *vs: all(ranks(v) is not None for v in vs)
    first = db.scalar("SELECT r.variant FROM runs r JOIN ranks k ON k.run_id = r.id WHERE r.kind='final' AND r.data_id=? LIMIT 1", (data.id,))
    assert first, "no evaluated runs for the current data; run:  python -m afhe eval"
    ranks(first)
    idx = shared["idx"]
    tgt = np.array([p.test[i][2] for i in idx])
    hlen = np.array([len(p.test[i][1]) for i in idx])
    seg = p.segment[tgt]
    masks = segment_masks(seg)
    wm = macro_weights(seg)
    tests, hyps = [], []

    def tst(endpoint, family, model, base, a, b, metric, segname, kind="sup", weight=None):
        """One paired test of arrays a, b [S, n] over the users of `segname` (warm_macro = all users with the macro weights)."""
        a, b = align(a, b)
        m = masks["all" if segname == "warm_macro" else segname]
        w = wm if segname == "warm_macro" else weight
        a, b = a[:, m], b[:, m]
        if w is not None:
            a, b = a * w[m], b * w[m]
        if not m.any():
            return None
        cl = None if segname in ("all", "warm", "warm_macro") else tgt[m]          # item-clustered resampling for segment endpoints
        r = superiority(a, b, cl, B, rng, alpha) if kind == "sup" else noninferiority(a, b, cl, B, rng, delta, alpha)
        rel = r["estimate"] / b.mean() if kind == "sup" and b.mean() else None
        t = {"endpoint": endpoint, "family": family, "model": model, "baseline": base, "metric": metric, "segment": segname, **r, "p_holm": None, "p_bh": None,
             "verdict": "", "detail": {"relative_gain": rel, "delta": delta if kind == "ni" else None}}
        tests.append(t)
        return t

    def sup(endpoint, family, model, base, metric, segname, kind="sup", weight=None):
        a, b = A(model, metric), A(base, metric)
        return None if a is None or b is None else tst(endpoint, family, model, base, a, b, metric, segname, kind, weight)

    def holm_family(ts, passed):
        ts = [t for t in ts if t]
        for t, adj in zip(ts, holm([t["p"] for t in ts])):
            t["p_holm"] = adj
            t["verdict"] = passed(t) if adj < alpha else "not shown"

    pool = [v for v in dict.fromkeys(S.best_baseline_from + [f"{v}+{k.upper()}" for k, names in cfg.eval.adjust.items() for v in names]) if have(v)]

    def strongest(metric, segment, names=None):
        sc = {v: val_score(db, v, data.id, metric, segment) for v in (names or pool)}
        sc = {v: x for v, x in sc.items() if x is not None}
        return max(sc, key=sc.get) if sc else None

    # ---- P1-P4 (proposed model at its validation-chosen gamma*)
    ref = {"P1": strongest("recall@50", "sparse"), "P2": strongest("cold:recall@20", "cold"), "P3": strongest("ndcg@10", "all"), "P3m": strongest("ndcg@10", "warm_macro")}
    prim = []
    if have("afhe") and all(ref.values()):
        prim += [sup("P1", "primary", "afhe", ref["P1"], "recall@50", "sparse"), sup("P2", "primary", "afhe", ref["P2"], "cold:recall@20", "cold")]
        rule = S.rule_gate
        if have("afhe", rule):
            def regret(name):  # oracle router = the best single expert per target (the collaborative expert is unavailable for cold targets)
                ex = [ranks(name, f"@{k}") for k in BRANCHES]
                if any(e is None for e in ex):
                    return None
                r = np.stack([e[1] for e in ex], -1)                                   # [S, n, 3]
                r[..., 2] = np.where(p.counts[tgt] == 0, np.inf, r[..., 2])
                return per_user(r.min(-1), "ndcg@10") - A(name, "ndcg@10")
            ra, rb = regret("afhe"), regret(rule)
            if ra is not None and rb is not None:
                prim.append(tst("P4", "primary", "afhe", rule, rb, ra, "routing regret (lower is better)", S.p4_segment))
        holm_family(prim, lambda t: "superior" if t["estimate"] > 0 else "not shown")
        for key, name, metric in (("P3", "P3", "ndcg@10"), ("P3m", "P3", "ndcg@10")):
            t = sup(name, "primary", "afhe", ref[key], metric, "all" if key == "P3" else "warm_macro", "ni")
            t["verdict"] = "non-inferior" if t["p"] < alpha else "not shown"             # intersection-union: each component at alpha, no correction
        log.info("strongest baselines (validation): " + ", ".join(f"{k} {v}" for k, v in ref.items()) + " | " +
                 " | ".join(f"{t['endpoint']}/{t['segment']} {t['verdict']} (est {t['estimate']:+.4f})" for t in tests if t["family"] == "primary"))
    else:
        log.warn("P1-P4 skipped: need evaluated runs of afhe, baselines with validation metrics, and eval views")
    # ---- accuracy model (ACC1-ACC3)
    if have("afhe_acc"):
        base_acc = strongest("ndcg@10", "all", [v for v in S.acc_baselines if have(v)])
        if base_acc:
            acc_ts = [sup("ACC1", "acc", "afhe_acc", base_acc, "ndcg@10", "all"), sup("ACC3", "acc", "afhe_acc", base_acc, "recall@10", "all")]
            if have("sasrec"):
                acc_ts.insert(1, sup("ACC2", "acc", "afhe_acc", "sasrec", "ndcg@10", "all"))
            holm_family(acc_ts, lambda t: "superior" if t["estimate"] > 0 else "not shown")
            for metric in ("ndcg@20", "mrr", "precision@10"):
                sup(f"E:{metric}/all", "exploratory", "afhe_acc", base_acc, metric, "all")
            log.info(f"accuracy model vs strongest baseline ({base_acc}): " + " | ".join(f"{t['endpoint']} {t['verdict']} (est {t['estimate']:+.4f}, p_holm {t['p_holm']:.3f})" for t in acc_ts))
        for v in cfg.analysis.acc_ablations:
            if have(v):
                sup(f"A:{v}", "exploratory", v, "afhe_acc", "ndcg@10", "all")
    # ---- ablations: delta vs A0 (afhe) on overall NDCG@10 and Sparse Recall@50
    for v in cfg.analysis.ablations:
        if have("afhe", v):
            sup(f"A:{v}", "exploratory", v, "afhe", "ndcg@10", "all")
            sup(f"A:{v}", "exploratory", v, "afhe", "recall@50", "sparse")
    ex = [t for t in tests if t["family"] == "exploratory"]
    for t, adj in zip(ex, bh([t["p2"] for t in ex])):
        t["p_bh"], t["verdict"] = adj, (_verdict_two_sided(t["ci_lo"], t["ci_hi"]) if adj < alpha else "similar")
    # ---- hypotheses
    def H(hid, text, ok, evidence=None):
        hyps.append((hid, text, "inconclusive (runs missing)" if ok is None else ("supported" if ok else "not supported"), evidence))

    def fmt(r):
        return f"{r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"

    def pairs(model, others, metric, segs):
        """superiority tests (not stored) of `model` vs each of `others` on each segment of `segs`; None when a run is missing."""
        rs = []
        for o in others:
            for sg in segs:
                a, b = A(model, metric), A(o, metric)
                if a is None or b is None:
                    return None
                a, b = align(a, b)
                m = masks[sg]
                rs.append(superiority(a[:, m], b[:, m], None if sg == "all" else tgt[m], B, rng, alpha))
        return rs

    def all_better(rs):
        return None if rs is None else all(r["ci_lo"] > 0 for r in rs)

    def ev(rs):
        return None if rs is None else "; ".join(fmt(r) for r in rs)

    r1 = [r for v in (("sasrec_text", "sasrec"), ("gru4rec_text", "gru4rec")) for r in (pairs(v[0], [v[1]], "recall@50", ["sparse"]) or [])]
    H("H1", "Text input beats ID-only input on Sparse Recall@50 for both the SASRec and the GRU encoder", all_better(r1) if len(r1) == 2 else None, ev(r1) if len(r1) == 2 else None)
    rs = []
    for m_, sg in (("ndcg@10", "all"), ("recall@50", "sparse")):
        if have("afhe", "e3_no_graph"):
            a, b = align(A("afhe", m_), A("e3_no_graph", m_))
            rs.append(noninferiority(a[:, masks[sg]], b[:, masks[sg]], None if sg == "all" else tgt[masks[sg]], B, rng, delta, alpha))
    H("H2", "The leak-free graph expert does not hurt: AFHE is non-inferior to the model without it on overall NDCG@10 and Sparse Recall@50", all(r["p"] < alpha for r in rs) if len(rs) == 2 else None,
      "; ".join(f"rel {r['estimate']:+.2%} lower bound {r['ci_lo']:+.2%}" for r in rs) or None)
    rs = [*(pairs("afhe", ["g1_unmasked"], "recall@50", ["cold"]) or []), *(pairs("afhe", ["g1_unmasked"], "cold:recall@20", ["cold"]) or [])]
    H("H3", "The availability-masked gate beats the unmasked gate on Cold items in both ranking pools", all_better(rs) if len(rs) == 2 else None, ev(rs) if len(rs) == 2 else None)
    rs = pairs("afhe", ["g5_insample_gate"], "recall@50", ["cold", "few"])
    H("H4", "The cross-fitted gate beats the in-sample gate on Cold and Few-shot items", all_better(rs), ev(rs))
    rs = pairs("afhe", ["r1_id_only", "r2_hard_switch"], "recall@50", ["few", "tail"])
    H("H5", "The shrinkage representation beats ID-only and the hard ID/content switch on Few-shot and Tail items", all_better(rs), ev(rs))
    rs = pairs("afhe", ["g3_rule_gate", "g2_count_gate"], "recall@50", ["sparse"])
    H("H6", "The learned content gate beats the count-rule gate and the count-only gate on Sparse Recall@50", all_better(rs), ev(rs))
    p4 = next((t for t in tests if t["endpoint"] == "P4"), None)
    H("H7", "The learned gate has lower routing regret than the count-rule gate (P4)", None if p4 is None else p4["verdict"] == "superior", p4 and f"{fmt(p4)}, p_holm {p4['p_holm']:.3f}")
    p1, p3s = next((t for t in tests if t["endpoint"] == "P1"), None), [t for t in tests if t["endpoint"] == "P3"]
    H("H8", "At gamma* AFHE raises Sparse Recall@50 over the strongest baseline AND stays non-inferior overall (P1 + P3)", None if p1 is None or len(p3s) < 2 else (p1["verdict"] == "superior" and all(t["verdict"] == "non-inferior" for t in p3s)),
      p1 and f"P1 {fmt(p1)}; P3 " + ", ".join(f"{t['segment']} {t['estimate']:+.2%}" for t in p3s))
    # ---- Pareto dominance on (overall NDCG@10, Sparse Recall@50)
    D, dom = [v for v in dict.fromkeys(S.dominance) if have(v)], []
    if len(D) > 1:
        ms = segment_masks(seg)["sparse"]
        mean = lambda v, m_, mask=None: A(v, m_).mean(0, keepdims=True) if mask is None else A(v, m_).mean(0, keepdims=True)[:, mask]
        ba = dict(zip(D, boot_stat([mean(v, "ndcg@10") for v in D], None, B, rng)))
        bs = dict(zip(D, boot_stat([mean(v, "recall@50", ms) for v in D], tgt[ms], B, rng))) if ms.any() else None
        for a in D:
            for b in D:
                if a == b or bs is None:
                    continue
                ea, es = float(mean(a, "ndcg@10").mean() - mean(b, "ndcg@10").mean()), float(mean(a, "recall@50", ms).mean() - mean(b, "recall@50", ms).mean())
                la, ls = np.percentile(ba[a] - ba[b], 100 * alpha / 2), np.percentile(bs[a] - bs[b], 100 * alpha / 2)
                dom.append((a, b, ea, float(la), es, float(ls), int(ea >= 0 and es >= 0 and (la > 0 or ls > 0))))
        beaten = lambda m_: [d[0] for d in dom if d[1] == m_ and d[6]]
        if "afhe" in D:
            H("H10", "AFHE is not Pareto-dominated by any baseline and dominates concatenation fusion", (not beaten("afhe")) and ("concat_fusion" not in D or any(d[:2] == ("afhe", "concat_fusion") and d[6] for d in dom)),
              f"dominated by: {', '.join(beaten('afhe')) or 'none'}")
    if not any(h[0] == "H10" for h in hyps):
        H("H10", "AFHE is not Pareto-dominated by any baseline and dominates concatenation fusion", None)
    # ---- debiased accuracy (SNIPS-style weights n_target^-rho, normalised) and unique hits
    rs = []
    for rho in S.debias_rho:
        w = np.maximum(p.counts[tgt], 1).astype(np.float64) ** -rho
        w = w * len(w) / w.sum()
        t = sup(f"D:snips{rho}", "descriptive", "afhe", ref["P1"], "recall@50", "all", weight=w) if have("afhe") and ref["P1"] else None
        rs.append(t)
    H("H11", "The advantage over the strongest baseline survives popularity debiasing (weights n^-rho, rho = " + ", ".join(map(str, S.debias_rho)) + ")",
      None if not rs or any(t is None for t in rs) else all(t["ci_lo"] > 0 for t in rs), "; ".join(fmt(t) for t in rs if t))
    if have("afhe") and ref["P1"]:
        a, b = A("afhe", "recall@50"), A(ref["P1"], "recall@50")
        a, b = align(a, b)
        r = superiority((a * (1 - b)), (b * (1 - a)), None, B, rng, alpha)
        H("H12", "AFHE finds more hits (top-50) that the strongest baseline misses than the reverse", r["ci_lo"] > 0, f"unique-hit rate difference {fmt(r)} vs {ref['P1']}")
    else:
        H("H12", "AFHE finds more hits (top-50) that the strongest baseline misses than the reverse", None)
    # ---- 2x2: gate (fixed weights / learned) x training scores (in-sample / out-of-fold)
    if have("afhe", "g5_insample_gate", "g4_fixed_weights", "g4_fixed_insample"):
        a, b, c, d = (A(v, "recall@50") for v in ("afhe", "g5_insample_gate", "g4_fixed_weights", "g4_fixed_insample"))
        k = min(len(a), len(b), len(c), len(d))
        m = masks["sparse"]
        r = superiority(((a[:k] - b[:k]) - (c[:k] - d[:k]))[:, m], np.zeros_like(a[:k])[:, m], tgt[m], B, rng, alpha)
        H("H15", "Out-of-fold training helps a learned gate more than a fixed-weight gate (interaction on Sparse Recall@50)", r["ci_lo"] > 0, f"interaction {fmt(r)}")
    else:
        H("H15", "Out-of-fold training helps a learned gate more than a fixed-weight gate (interaction on Sparse Recall@50)", None)
    # ---- metric robustness: sign of the Sparse difference to the strongest baseline over all cut-offs and metrics
    if have("afhe") and ref["P1"]:
        signs = []
        for m_ in cfg.eval.ks:
            for nm in ("ndcg", "recall"):
                a, b = align(A("afhe", f"{nm}@{m_}"), A(ref["P1"], f"{nm}@{m_}"))
                signs.append(float((a - b)[:, masks["sparse"]].mean()) > 0)
        H("H18", "The Sparse advantage keeps its sign for every cut-off K and for NDCG and Recall", all(signs), f"{sum(signs)} of {len(signs)} cells positive vs {ref['P1']}")
    else:
        H("H18", "The Sparse advantage keeps its sign for every cut-off K and for NDCG and Recall", None)
    r = pairs("sasrec_text", ["sasrec"], "ndcg@10", ["all"])
    H("H19", "Accuracy track: text input raises overall NDCG@10 of SASRec", all_better(r), ev(r))
    r = pairs("afhe_acc", ["acc_no_graph"], "ndcg@10", ["all"])
    H("H20", "Accuracy track: the collaborative expert raises overall NDCG@10 of the accuracy-only model", all_better(r), ev(r))
    for hid, text, why in (("H9", "Transfer across data sets", "needs data sets B and C"), ("H13", "Soft hits (same category as the target)", "needs item categories"),
                           ("H14", "Gains grow with training-data scale", "needs a data-fraction series"), ("H16", "Availability information explains the gain of the masked gate", "extended study F4 vs G1"),
                           ("H17", "Expert contributions (Shapley lattice)", "extended study"), ("H21", "Seed ensembles", "needs stored scores"),
                           ("H22", "Rank stability across seeds and data sets", "needs several data sets"), ("H23", "Accuracy gains grow with training-data scale", "needs a data-fraction series")):
        hyps.append((hid, text, f"not computed ({why})", None))
    hyps.sort(key=lambda h: int(h[0][1:]))
    # ---- warm-up curves and history-length strata of the dominance models
    strata = []
    cbin, hbin = np.digitize(p.counts[tgt], BIN_EDGES), np.digitize(hlen, (5, 10, 20, 50))
    for v in D:
        for kind, bins in (("count", cbin), ("hist", hbin)):
            for k in np.unique(bins):
                m = bins == k
                for metric in ("ndcg@10", "recall@50"):
                    strata.append((v, kind, int(k), metric, float(A(v, metric)[:, m].mean()), int(m.sum())))
    # ---- seed noise vs the margin (thesis 7.15 / appendix C: delta must exceed twice the seed standard deviation)
    cv = {}
    for v in dict.fromkeys(S.best_baseline_from + ["afhe"]):
        x = [r[0] for r in db.all("SELECT m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.data_id=? AND r.kind='final' AND m.split='test' "
                                  "AND m.segment='all' AND m.metric='ndcg@10'", (v, data.id))]
        if len(x) > 1 and np.mean(x) > 0:
            cv[v] = round(100 * float(np.std(x, ddof=1) / np.mean(x)), 2)
    if cv and 2 * max(cv.values()) > 100 * delta:
        log.warn(f"twice the seed-to-seed variation of overall NDCG@10 ({2 * max(cv.values()):.1f}%) exceeds the margin {delta:.1%}: enlarge the margin or the number of seeds BEFORE reading P3 (thesis 7.15)")
    with db.tx():
        for tb in ("tests", "hypotheses", "dominance", "strata"):
            db.run(f"DELETE FROM {tb} WHERE data_id=?", (data.id,))
        db.many("INSERT INTO tests(endpoint, family, model, baseline, metric, segment, n, estimate, ci_lo, ci_hi, p, p_holm, p_bh, verdict, detail, data_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(t["endpoint"], t["family"], t["model"], t["baseline"], t["metric"], t["segment"], t["n"], t["estimate"], t["ci_lo"], t["ci_hi"], t["p"], t["p_holm"], t["p_bh"],
                  t["verdict"], json.dumps(t["detail"]), data.id) for t in tests])
        db.many("INSERT INTO hypotheses(id, statement, verdict, evidence, data_id) VALUES (?,?,?,?,?)", [(*h, data.id) for h in hyps])
        db.many("INSERT INTO dominance(model, other, d_all, lo_all, d_sparse, lo_sparse, dominates, data_id) VALUES (?,?,?,?,?,?,?,?)", [(*d, data.id) for d in dom])
        db.many("INSERT INTO strata(model, kind, key, metric, value, n, data_id) VALUES (?,?,?,?,?,?,?)", [(*s, data.id) for s in strata])
    db.stage_finish("stats", fingerprint(cfg, "stats", extra=data.id), time.time() - t0,
                    {"tests": len(tests), "strongest": ref, "hypotheses": {h[0]: h[2] for h in hyps}, "seed_cv_pct": cv, "delta_rel": delta, "bootstrap": B})
    for hid, text, verdict, evd in hyps:
        log.info(f"{hid} {verdict}: {text}" + (f" | {evd}" if evd else ""))
    log.info(f"statistics finished: {len(tests)} tests in {fmt_time(time.time() - t0)}")
