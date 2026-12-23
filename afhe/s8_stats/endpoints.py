"""The confirmatory endpoints (P1-P4, ACC1-ACC3) and the exploratory ablation deltas of thesis 7.15."""
import numpy as np
from ..constants import BRANCHES, COLLABORATIVE
from ..metrics import per_user
from .inference import bh


def routing_regret(ev, name):
    """Per-user regret of a model's router: NDCG@10 of the oracle router (the best single expert per target; the collaborative expert is unavailable for a
    cold target) minus the NDCG@10 of the fused model. [seeds, users], lower is better; None when single-expert ranks were not stored."""
    experts = [ev.ranks(name, f"@{k}") for k in BRANCHES]
    if any(e is None for e in experts):
        return None
    ranks = np.stack([e[1] for e in experts], -1)                                   # [seeds, users, experts]
    g = BRANCHES.index(COLLABORATIVE)
    ranks[..., g] = np.where(ev.cold_target, np.inf, ranks[..., g])
    return per_user(ranks.min(-1), "ndcg@10") - ev.metric(name, "ndcg@10")


def primary(ev, t, log):
    """P1-P4 for the proposed model at its validation-chosen gamma*. -> {endpoint: strongest baseline chosen on validation} (None values when runs are missing).
      P1 Sparse Recall@50, P2 Cold Recall@20 in the cold-only pool, P4 routing regret on `stats.p4_segment`: superiority, Holm over the three.
      P3 overall and warm-macro NDCG@10: non-inferiority, intersection-union (each component at alpha, no correction)."""
    S = ev.cfg.stats
    ref = {"P1": ev.strongest("recall@50", "sparse"), "P2": ev.strongest("cold:recall@20", "cold"),
           "P3": ev.strongest("ndcg@10", "all"), "P3m": ev.strongest("ndcg@10", "warm_macro")}
    if not (ev.has("afhe") and all(ref.values())):
        log.warn("P1-P4 skipped: need evaluated runs of afhe, baselines with validation metrics, and eval views")
        return ref
    family = [t.compare("P1", "primary", "afhe", ref["P1"], "recall@50", "sparse"), t.compare("P2", "primary", "afhe", ref["P2"], "cold:recall@20", "cold")]
    rule = S.rule_gate
    regret_learned, regret_rule = routing_regret(ev, "afhe"), routing_regret(ev, rule) if ev.has(rule) else None
    if regret_learned is not None and regret_rule is not None:
        family.append(t.paired("P4", "primary", "afhe", rule, regret_rule, regret_learned, "routing regret (lower is better)", S.p4_segment))
    t.holm(family, lambda x: "superior" if x["estimate"] > 0 else "not shown")
    for key, segment in (("P3", "all"), ("P3m", "warm_macro")):
        row = t.compare("P3", "primary", "afhe", ref[key], "ndcg@10", segment, "ni")
        if row:
            row["verdict"] = "non-inferior" if row["p"] < t.alpha else "not shown"
    for segment in ("head", "mid"):      # guardrails (secondary): the accuracy on the popular items must not collapse; reported as underpowered when the interval is wider than twice the margin
        base = ev.strongest("ndcg@10", segment)
        row = t.compare(f"G:{segment}", "guardrail", "afhe", base, "ndcg@10", segment, "ni", delta=S.delta_guard) if base else None
        if row:
            row["verdict"] = "underpowered" if row["ci_hi"] - row["ci_lo"] > 2 * S.delta_guard else ("within margin" if row["p"] < t.alpha else "not shown")
    log.info("strongest baselines (validation): " + ", ".join(f"{k} {v}" for k, v in ref.items()) + " | " +
             " | ".join(f"{x['endpoint']}/{x['segment']} {x['verdict']} (est {x['estimate']:+.4f})" for x in t.tests if x["family"] == "primary"))
    return ref


def accuracy(ev, t, log):
    """ACC1-ACC3 (Holm): the accuracy-only model against the strongest accuracy baseline (validation) and against SASRec; exploratory deltas of its ablations."""
    cfg = ev.cfg
    if not ev.has("afhe_acc"):
        return
    base = ev.strongest("ndcg@10", "all", [v for v in cfg.stats.acc_baselines if ev.has(v)])
    if base:
        family = [t.compare("ACC1", "acc", "afhe_acc", base, "ndcg@10", "all"), t.compare("ACC3", "acc", "afhe_acc", base, "recall@10", "all")]
        if ev.has("sasrec"):
            family.insert(1, t.compare("ACC2", "acc", "afhe_acc", "sasrec", "ndcg@10", "all"))
        t.holm(family, lambda x: "superior" if x["estimate"] > 0 else "not shown")
        for metric in ("ndcg@20", "mrr", "precision@10"):
            t.compare(f"E:{metric}/all", "exploratory", "afhe_acc", base, metric, "all")
        log.info(f"accuracy model vs strongest baseline ({base}): " + " | ".join(f"{x['endpoint']} {x['verdict']} (est {x['estimate']:+.4f}, p_holm {x['p_holm']:.3f})" for x in family if x))
    for v in cfg.analysis.acc_ablations:
        if ev.has(v):
            t.compare(f"A:{v}", "exploratory", v, "afhe_acc", "ndcg@10", "all")


def ablations(ev, t):
    """Delta of every ablation against A0 (afhe) on overall NDCG@10 and Sparse Recall@50, then Benjamini-Hochberg over all exploratory tests."""
    for v in ev.cfg.analysis.ablations:
        if ev.has("afhe", v):
            t.compare(f"A:{v}", "exploratory", v, "afhe", "ndcg@10", "all")
            t.compare(f"A:{v}", "exploratory", v, "afhe", "recall@50", "sparse")
    exploratory = [x for x in t.tests if x["family"] == "exploratory"]
    for x, adjusted in zip(exploratory, bh([x["p2"] for x in exploratory])):
        x["p_bh"] = adjusted
        x["verdict"] = ("better" if x["ci_lo"] > 0 else "worse" if x["ci_hi"] < 0 else "similar") if adjusted < t.alpha else "similar"
