"""STAGE 8  STATS  (thesis 7.14)   all inference works on per-user metrics averaged over seeds (paired by user), 10,000-resample bootstrap
  P1  Sparse NDCG@10  AFHE > best baseline          superiority      \\
  P2  Cold   NDCG@10  AFHE > best baseline          superiority       } Holm over P1-P3
  P3  overall NDCG@10 AFHE >= best baseline*(1-d)   non-inferiority  /
  P4  Spearman(log(1+n_i), g_L) over items, bootstrap CI over items
  ACC1-3  afhe_acc vs the best baseline: overall NDCG@10, vs SASRec NDCG@10, overall Recall@10 (Holm over ACC1-ACC3)
  H1-H7 hypotheses and the ablation deltas are exploratory (uncorrected). The best baseline is chosen on validation, never on test."""
import json
import time
import numpy as np
from .config import fingerprint
from .data import load_data
from .db import from_blob
from .metrics import per_user, segment_masks
from .progress import fmt_time
from .s2_protocol import SEGMENTS


# ---------------------------------------------------------------- pure statistics
def holm(ps):
    """Holm step-down adjusted p-values (same order as the input)."""
    order, m = np.argsort(ps), len(ps)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def _chunks(n, B, rng, chunk=500):
    for done in range(0, B, chunk):
        yield rng.integers(0, n, (min(chunk, B - done), n))


def boot_means(arrays, B, rng):
    """Bootstrap means of several per-user arrays under the SAME user resamples (paired)."""
    out = [[] for _ in arrays]
    for idx in _chunks(len(arrays[0]), B, rng):
        for o, a in zip(out, arrays):
            o.append(a[idx].mean(1))
    return [np.concatenate(o) for o in out]


def superiority(a, b, B, rng, alpha):
    d = a - b
    (bd,) = boot_means([d], B, rng)
    lo, hi = np.percentile(bd, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi), "p": float((1 + (bd <= 0).sum()) / (B + 1)), "n": len(d)}


def noninferiority(a, b, B, rng, delta, alpha):
    """H0: mean(a)/mean(b) - 1 <= -delta.  ci_lo = one-sided (1-alpha) lower bound of the relative difference."""
    ma, mb = boot_means([a, b], B, rng)
    rel = ma / np.where(mb == 0, np.nan, mb) - 1
    return {"estimate": float(a.mean() / b.mean() - 1), "ci_lo": float(np.nanpercentile(rel, 100 * alpha)), "ci_hi": float(np.nanpercentile(rel, 100 * (1 - alpha))),
            "p": float((1 + (rel <= -delta).sum()) / (B + 1)), "n": len(a)}


def boot_gain(a, b, seg, names, B, rng):
    """Bootstrap relative gain of a over b inside each named segment (users resampled jointly across segments)."""
    ids, out = {n: k for k, n in enumerate(SEGMENTS)}, {n: [] for n in names}
    for idx in _chunks(len(a), B, rng):
        sa, sb, sg = a[idx], b[idx], seg[idx]
        for n in names:
            m = sg == ids[n]
            cnt = np.maximum(m.sum(1), 1)
            mb = (sb * m).sum(1) / cnt
            out[n].append((sa * m).sum(1) / cnt / np.where(mb == 0, np.nan, mb) - 1)
    return {n: np.concatenate(v) for n, v in out.items()}


def _rank(x):
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]  # average ranks for ties


def spearman(x, y):
    return float(np.corrcoef(_rank(x), _rank(y))[0, 1])


def boot_spearman(x, y, B, rng):
    n, vals = len(x), np.empty(B)
    for b in range(B):
        i = rng.integers(0, n, n)
        vals[b] = spearman(x[i], y[i])
    return vals


# ---------------------------------------------------------------- data access
def load_ranks(db, variant, data_id):
    rows = db.all("SELECT k.idx, k.ranks FROM runs r JOIN ranks k ON k.run_id = r.id WHERE r.kind='final' AND r.status='done' AND r.data_id=? AND r.variant=? "
                  "AND k.split='test' ORDER BY r.seed", (data_id, variant))
    if not rows:
        return None
    idx = from_blob(rows[0]["idx"])
    assert all((from_blob(r["idx"]) == idx).all() for r in rows), f"{variant}: seeds were evaluated on different test users"
    return idx, np.stack([from_blob(r["ranks"]) for r in rows]).astype(np.float64)


def best_of(db, names, data_id, cold_aware):
    """Best variant of `names` by mean VALIDATION NDCG@10 (warm, plus cold for cold-aware pools)."""
    rows = db.all("SELECT variant, AVG(val_warm) w, AVG(val_cold) c FROM runs WHERE kind='final' AND status='done' AND data_id=? AND variant IN (%s) GROUP BY variant"
                  % ",".join("?" * len(names)), (data_id, *names))
    return max(rows, key=lambda r: r["w"] + (r["c"] if cold_aware else 0))["variant"] if rows else None


def _verdict_two_sided(lo, hi):
    return "better" if lo > 0 else "worse" if hi < 0 else "similar"


def run(cfg, db, log, force=False):
    t0, data, S = time.time(), load_data(db, cfg), cfg.stats
    rng, B, alpha, delta = np.random.default_rng(cfg.seed), S.bootstrap, S.alpha, S.delta_rel
    cache, shared = {}, {}

    def ranks(v):
        if v not in cache:
            cache[v] = load_ranks(db, v, data.id)
            if cache[v] is not None:
                shared.setdefault("idx", cache[v][0])
                assert (cache[v][0] == shared["idx"]).all(), "variants were evaluated on different test users; re-run eval"
        return cache[v]

    def U(v, metric):
        r = ranks(v)
        return None if r is None else np.mean([per_user(x, metric) for x in r[1]], axis=0)

    have = lambda *vs: all(ranks(v) is not None for v in vs)
    first = db.scalar("SELECT r.variant FROM runs r JOIN ranks k ON k.run_id = r.id WHERE r.kind='final' AND r.data_id=? LIMIT 1", (data.id,))
    assert first, "no evaluated runs for the current data; run:  python -m afhe eval"
    ranks(first)
    idx = shared["idx"]
    seg = data.p.segment[[data.p.test[i][2] for i in idx]]
    masks = segment_masks(seg)
    tests, hyps = [], []

    def sup(endpoint, family, model, base, metric, segname, kind="sup"):
        a, b, m = U(model, metric), U(base, metric), masks[segname]
        r = superiority(a[m], b[m], B, rng, alpha) if kind == "sup" else noninferiority(a[m], b[m], B, rng, delta, alpha)
        rel = r["estimate"] / b[m].mean() if kind == "sup" and b[m].mean() else None
        t = {"endpoint": endpoint, "family": family, "model": model, "baseline": base, "metric": metric, "segment": segname, **r, "p_holm": None,
             "verdict": "", "detail": {"relative_gain": rel, "delta": delta if kind == "ni" else None}}
        tests.append(t)
        return t

    def holm_family(ts, passed):
        for t, adj in zip(ts, holm([t["p"] for t in ts])):
            t["p_holm"] = adj
            t["verdict"] = passed(t) if adj < alpha else "not shown"

    # ---- P1-P3 (AFHE vs best baseline, chosen on validation)
    base = best_of(db, [v for v in S.best_baseline_from if ranks(v) is not None], data.id, True) if have("afhe") else None
    if base:
        p1, p2, p3 = sup("P1", "primary", "afhe", base, "ndcg@10", "sparse"), sup("P2", "primary", "afhe", base, "ndcg@10", "cold"), sup("P3", "primary", "afhe", base, "ndcg@10", "all", "ni")
        holm_family([p1, p2, p3], lambda t: "non-inferior" if t["endpoint"] == "P3" else ("superior" if t["estimate"] > 0 else "not shown"))
        log.info(f"best baseline (validation): {base} | " + " | ".join(f"{t['endpoint']} {t['verdict']} (est {t['estimate']:+.4f}, p_holm {t['p_holm']:.3f})" for t in (p1, p2, p3)))
    else:
        log.warn("P1-P3 skipped: no evaluated runs of afhe and a baseline")
    # ---- P4 / H5: gate weight on semantic evidence vs training count
    p4 = g_cold = None
    items = db.all("SELECT g.branches, g.data FROM gate_items g JOIN runs r ON r.id = g.run_id WHERE r.variant='afhe' AND r.data_id=?", (data.id,))
    if items and "L" in items[0]["branches"]:
        gl = np.mean([from_blob(r["data"])[:, r["branches"].index("L")] for r in items], axis=0)
        lc = np.log1p(data.p.counts[1:])
        est, boots = spearman(lc, gl), boot_spearman(lc, gl, min(B, 2000), rng)
        p4 = {"endpoint": "P4", "family": "primary", "model": "afhe", "baseline": None, "metric": "spearman(log1p(n_i), g_L)", "segment": "items", "n": len(lc), "estimate": est,
              "ci_lo": float(np.nanpercentile(boots, 2.5)), "ci_hi": float(np.nanpercentile(boots, 97.5)), "p": None, "p_holm": None, "detail": {}}
        p4["verdict"] = "negative correlation" if p4["ci_hi"] < 0 else "not shown"
        tests.append(p4)
        g_cold = db.scalar("SELECT AVG(g.g_g) FROM gate g JOIN runs r ON r.id = g.run_id WHERE r.variant='afhe' AND r.data_id=? AND g.grp='segment' AND g.key='cold'", (data.id,))
        log.info(f"P4: Spearman {est:+.3f} [{p4['ci_lo']:+.3f}, {p4['ci_hi']:+.3f}] | mean g_G on cold items: {g_cold if g_cold is None else round(g_cold, 3)}")
    # ---- accuracy model (ACC1-ACC3)
    acc_ts = []
    if have("afhe_acc"):
        base_acc = best_of(db, [v for v in S.acc_baselines if ranks(v) is not None], data.id, False)
        if base_acc:
            acc_ts = [sup("ACC1", "acc", "afhe_acc", base_acc, "ndcg@10", "all"), sup("ACC3", "acc", "afhe_acc", base_acc, "recall@10", "all")]
            if have("sasrec"):
                acc_ts.insert(1, sup("ACC2", "acc", "afhe_acc", "sasrec", "ndcg@10", "all"))
            holm_family(acc_ts, lambda t: "superior" if t["estimate"] > 0 else "not shown")
            for metric, segname in (("ndcg@20", "all"), ("mrr", "all"), ("ndcg@10", "warm"), ("precision@10", "all")):
                sup(f"E:{metric}/{segname}", "exploratory", "afhe_acc", base_acc, metric, segname)
            log.info(f"accuracy model vs best baseline ({base_acc}): " + " | ".join(f"{t['endpoint']} {t['verdict']} (est {t['estimate']:+.4f}, rel {t['detail']['relative_gain'] or 0:+.1%}, p_holm {t['p_holm']:.3f})" for t in acc_ts))
        for v in cfg.analysis.acc_ablations:
            if have(v):
                sup(f"A:{v}", "exploratory", v, "afhe_acc", "ndcg@10", "all")
    # ---- ablations: delta vs A0 (afhe), overall and sparse
    for v in cfg.analysis.ablations:
        if have("afhe", v):
            for segname in ("all", "sparse"):
                sup(f"A:{v}", "exploratory", v, "afhe", "ndcg@10", segname)
    for t in tests:
        if t["family"] == "exploratory":
            t["verdict"] = _verdict_two_sided(t["ci_lo"], t["ci_hi"])
    # ---- hypotheses H1-H7
    def pair(model, other, segname="sparse"):
        if not have(model, other):
            return None
        a, b, m = U(model, "ndcg@10"), U(other, "ndcg@10"), masks[segname]
        return superiority(a[m], b[m], B, rng, alpha)

    def H(hid, text, ok, evidence):
        hyps.append((hid, text, "inconclusive (runs missing)" if ok is None else ("supported" if ok else "not supported"), evidence))
    r = pair("sasrec_text", "sasrec")
    H("H1", "SASRec with semantic input beats ID-only SASRec on Sparse items", None if r is None else r["ci_lo"] > 0, r and f"diff {r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    single = best_of(db, [v for v in S.single_branch if ranks(v) is not None], data.id, True)
    r1, r2 = (pair("afhe", single) if single else None), pair("afhe", "a8_fixed_weights")
    H("H2", "AFHE beats the best single-branch model and tuned fixed-weight fusion on Sparse items", None if r1 is None or r2 is None else (r1["ci_lo"] > 0 and r2["ci_lo"] > 0),
      r1 and r2 and f"vs {single}: {r1['estimate']:+.4f} [{r1['ci_lo']:+.4f}, {r1['ci_hi']:+.4f}]; vs fixed weights: {r2['estimate']:+.4f} [{r2['ci_lo']:+.4f}, {r2['ci_hi']:+.4f}]")
    r = pair("afhe", "a9_rule_gate")
    H("H3", "The learned content gate beats the count-rule gate on Sparse items", None if r is None else r["ci_lo"] > 0, r and f"diff {r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    if base and have("afhe"):
        a, b = U("afhe", "ndcg@10"), U(base, "ndcg@10")
        gains = boot_gain(a, b, seg, ["head", "few", "cold"], B, rng)
        gaps = {n: gains[n] - gains["head"] for n in ("few", "cold")}
        lo = {n: float(np.nanpercentile(v, 100 * alpha)) for n, v in gaps.items()}
        H("H4", "Relative gains over the best baseline are larger on Cold and Few items than on Head items", all(v > 0 for v in lo.values()),
          "gain(cold)-gain(head) lower bound " + f"{lo['cold']:+.3f}, gain(few)-gain(head) lower bound {lo['few']:+.3f} (one-sided {1 - alpha:.0%})")
    else:
        H("H4", "Relative gains over the best baseline are larger on Cold and Few items than on Head items", None, None)
    H("H5", "The gate shifts weight to semantic evidence as interactions decrease (P4 < 0) and g_G on Cold items is <= 0.05", None if p4 is None else (p4["ci_hi"] < 0 and (g_cold or 1) <= 0.05),
      p4 and f"Spearman {p4['estimate']:+.3f} [{p4['ci_lo']:+.3f}, {p4['ci_hi']:+.3f}], mean g_G cold {g_cold if g_cold is None else round(g_cold, 3)}")
    r = pair("afhe", "a1_count_gate")
    H("H6", "The content-aware gate beats the count-only gate on Sparse items", None if r is None else r["ci_lo"] > 0, r and f"diff {r['estimate']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    p3 = next((t for t in tests if t["endpoint"] == "P3"), None)
    H("H7", f"Overall NDCG@10 is not worse than the best baseline by more than {delta:.1%} (non-inferiority, P3)", None if p3 is None else p3["verdict"] == "non-inferior",
      p3 and f"relative difference {p3['estimate']:+.2%}, lower bound {p3['ci_lo']:+.2%}, p_holm {p3['p_holm']:.3f}")
    # ---- seed noise vs the margin (is delta larger than run-to-run variation?)
    cv = {}
    for v in dict.fromkeys(S.best_baseline_from + ["afhe"]):
        x = [r[0] for r in db.all("SELECT m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.data_id=? AND r.kind='final' AND m.split='test' "
                                  "AND m.segment='all' AND m.metric='ndcg@10'", (v, data.id))]
        if len(x) > 1 and np.mean(x) > 0:
            cv[v] = round(100 * float(np.std(x, ddof=1) / np.mean(x)), 2)
    if cv and max(cv.values()) > 100 * delta:
        log.warn(f"seed-to-seed variation of overall NDCG@10 reaches {max(cv.values())}% (> margin {delta:.1%}): consider a larger margin before looking at P3 (thesis 7.14)")
    with db.tx():
        db.run("DELETE FROM tests WHERE data_id=?", (data.id,))
        db.run("DELETE FROM hypotheses WHERE data_id=?", (data.id,))
        db.many("INSERT INTO tests(endpoint, family, model, baseline, metric, segment, n, estimate, ci_lo, ci_hi, p, p_holm, verdict, detail, data_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [(t["endpoint"], t["family"], t["model"], t["baseline"], t["metric"], t["segment"], t["n"], t["estimate"], t["ci_lo"], t["ci_hi"], t["p"], t["p_holm"],
                  t["verdict"], json.dumps(t["detail"]), data.id) for t in tests])
        db.many("INSERT INTO hypotheses(id, statement, verdict, evidence, data_id) VALUES (?,?,?,?,?)", [(*h, data.id) for h in hyps])
    db.stage_finish("stats", fingerprint(cfg, "stats", extra=data.id), time.time() - t0,
                    {"tests": len(tests), "best_baseline": base, "hypotheses": {h[0]: h[2] for h in hyps}, "seed_cv_pct": cv, "delta_rel": delta, "bootstrap": B})
    for hid, text, verdict, ev in hyps:
        log.info(f"{hid} {verdict}: {text}" + (f" | {ev}" if ev else ""))
    log.info(f"statistics finished: {len(tests)} tests in {fmt_time(time.time() - t0)}")
