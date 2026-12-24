"""Descriptive analyses: Pareto dominance (7.19), warm-up and history-length strata (7.18b), seed noise against the margin (7.15)."""
import numpy as np
from ..s4_models import BIN_EDGES
from .inference import boot_stat


def dominance(ev, t):
    """Pairwise Pareto dominance of the models in `stats.dominance` on (overall NDCG@10, Sparse Recall@50). a dominates b when a is not worse on either axis and its
    lower confidence bound is above 0 on at least one. -> (models, [(a, b, d_all, lo_all, d_sparse, lo_sparse, dominates)])."""
    models = [v for v in dict.fromkeys(ev.cfg.stats.dominance) if ev.has(v)]
    rows = []
    sparse = ev.masks["sparse"]
    if len(models) < 2 or not sparse.any():
        return models, rows
    seed_mean = lambda v, metric, mask=slice(None): ev.metric(v, metric).mean(0, keepdims=True)[:, mask]
    boot_all = dict(zip(models, boot_stat([seed_mean(v, "ndcg@10") for v in models], None, t.B, t.rng)))
    boot_sparse = dict(zip(models, boot_stat([seed_mean(v, "recall@50", sparse) for v in models], ev.target[sparse], t.B, t.rng)))
    low = 100 * t.alpha / 2
    for a in models:
        for b in models:
            if a == b:
                continue
            d_all = float(seed_mean(a, "ndcg@10").mean() - seed_mean(b, "ndcg@10").mean())
            d_sparse = float(seed_mean(a, "recall@50", sparse).mean() - seed_mean(b, "recall@50", sparse).mean())
            lo_all, lo_sparse = np.percentile(boot_all[a] - boot_all[b], low), np.percentile(boot_sparse[a] - boot_sparse[b], low)
            rows.append((a, b, d_all, float(lo_all), d_sparse, float(lo_sparse), int(d_all >= 0 and d_sparse >= 0 and (lo_all > 0 or lo_sparse > 0))))
    return models, rows


def strata(ev, models):
    """Mean NDCG@10 / Recall@50 over seeds by the training count of the target item (warm-up curve) and by history length. -> [(model, kind, bin, metric, value, n)]."""
    p = ev.data.p
    count_bin = np.digitize(p.counts[ev.target], BIN_EDGES)
    history_bin = np.digitize(ev.history_length, np.unique(np.quantile(p.ucount[p.ucount > 0], [0.2, 0.4, 0.6, 0.8])))      # edges frozen from the TRAINING history lengths (thesis 7.18)
    rows = []
    for v in models:
        for kind, bins in (("count", count_bin), ("hist", history_bin)):
            for k in np.unique(bins):
                mask = bins == k
                for metric in ("ndcg@10", "recall@50"):
                    rows.append((v, kind, int(k), metric, float(ev.metric(v, metric)[:, mask].mean()), int(mask.sum())))
    by = {(v, kind, k, metric): val for v, kind, k, metric, val, _ in rows}
    for a, b in ev.cfg.stats.crossover_pairs:       # crossover n*: the first count bin in which the first model is at least as good as the second
        if a in models and b in models:
            first = next((k for k in range(len(BIN_EDGES) + 1) if by.get((a, "count", k, "ndcg@10"), -1) >= by.get((b, "count", k, "ndcg@10"), 2)), -1)
            rows.append((f"{a}>={b}", "crossover", first, "first_count_bin", float(first), 0))
    return rows


def taxonomy(ev, models):
    """Where the misses of a model come from (thesis 7.18). Among the test targets ranked below 10 by the fused model, the first class that applies:
    unrecoverable (no available expert ranks the target within the top 1,000), routing failure (an expert ranks it within the top 50, the fusion does not),
    cold target outranked by warm items, short item text (below the 25th percentile of text length), other. -> [(model, class, share, n misses)]."""
    from ..constants import BRANCHES, COLLABORATIVE
    rows, short = [], ev.data.ntok[ev.target] <= np.quantile(ev.data.ntok[1:], 0.25)
    for v in models:
        experts, fused = [ev.ranks(v, f"@{k}") for k in BRANCHES], ev.ranks(v)
        if fused is None or any(e is None for e in experts):
            continue
        ex = np.stack([e[1] for e in experts], -1)
        ex[..., BRANCHES.index(COLLABORATIVE)] = np.where(ev.cold_target, np.inf, ex[..., BRANCHES.index(COLLABORATIVE)])
        best, miss = ex.min(-1), fused[1] >= 10
        cls = np.select([best >= 1000, best < 50, ev.cold_target, short], ["unrecoverable", "routing failure", "cold outranked by warm", "short text"], "other")
        total = int(miss.sum())
        rows += [(v, c, float(((cls == c) & miss).sum() / max(total, 1)), total) for c in ("unrecoverable", "routing failure", "cold outranked by warm", "short text", "other")]
    return rows


def seed_noise(ev):
    """Coefficient of variation (%) of the overall test NDCG@10 over the seeds of each baseline and of afhe; thesis 7.15: the margin must exceed twice this."""
    cv = {}
    for v in dict.fromkeys(ev.cfg.stats.best_baseline_from + ["afhe"]):
        values = [r[0] for r in ev.db.all("SELECT m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.data_id=? AND r.kind='final' "
                                          "AND m.split='test' AND m.segment='all' AND m.metric='ndcg@10'", (v, ev.data.id))]
        if len(values) > 1 and np.mean(values) > 0:
            cv[v] = round(100 * float(np.std(values, ddof=1) / np.mean(values)), 2)
    return cv
