"""Accuracy-track tournament (thesis 8.5): which models are the best at overall accuracy, and which are statistically indistinguishable from the best.
Win matrix of paired bootstrap differences in overall NDCG@10 (user resamples shared by all models, Holm over all pairs), Copeland score (wins - losses),
Bradley-Terry strength from seed-level wins (bootstrap over seeds), top tier = the best model and every model not significantly worse than it, mean rank over metrics."""
import numpy as np
from .inference import boot_stat, holm

METRICS = ("ndcg@10", "recall@20", "mrr", "precision@10")


def _bradley_terry(wins, iters=200):
    """Strengths p_i from the win-count matrix wins[i, j] by the minorise-maximise iteration, normalised to geometric mean 1."""
    n = len(wins)
    p, games = np.ones(n), wins + wins.T
    for _ in range(iters):
        denom = (games / (p[:, None] + p[None, :] + 1e-12)).sum(1)
        p = (wins.sum(1) + 1e-3) / (denom + 1e-12)
        p = p / np.exp(np.log(p).mean())
    return p


def _seed_means(ev, models, metric):
    return [ev.metric(m, metric).mean(1) for m in models]


def _wins(seed_means, rng=None):
    """wins[i, j] = number of seeds in which model i beats model j (a one-run model is compared with every seed of the other)."""
    n, longest = len(seed_means), max(len(s) for s in seed_means)
    pick = None if rng is None else rng.integers(0, longest, longest)
    at = lambda s: np.resize(s, longest) if len(s) != longest else s
    arr = np.stack([at(s) for s in seed_means])
    arr = arr if pick is None else arr[:, pick]
    return np.array([[float((arr[i] > arr[j]).sum()) if i != j else 0.0 for j in range(n)] for i in range(n)])


def run(ev, t):
    """-> (win-matrix rows, tournament rows) for the models of stats.tournament_models that were evaluated."""
    models = [m for m in dict.fromkeys(ev.cfg.stats.tournament_models) if ev.has(m)]
    if len(models) < 3:
        return [], []
    mean = [ev.metric(m, "ndcg@10").mean(0, keepdims=True) for m in models]
    boots = boot_stat(mean, None, t.B, t.rng)
    est = np.array([float(x.mean()) for x in mean])
    pairs, raw = [], []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            d = boots[i] - boots[j]
            p = min(1.0, 2 * min((1 + (d <= 0).sum()) / (t.B + 1), (1 + (d >= 0).sum()) / (t.B + 1)))
            pairs.append((i, j, float(est[i] - est[j]), *np.percentile(d, [100 * t.alpha / 2, 100 * (1 - t.alpha / 2)])))
            raw.append(p)
    adj = holm(raw)
    matrix, score = [], np.zeros(len(models))
    for (i, j, d, lo, hi), p in zip(pairs, adj):
        win = d > 0 and p < t.alpha
        lose = d < 0 and p < t.alpha
        score[i] += win - lose
        score[j] += lose - win
        outcome = "win" if win else "loss" if lose else "tie"
        matrix += [(models[i], models[j], d, float(lo), float(hi), p, outcome), (models[j], models[i], -d, float(-hi), float(-lo), p, {"win": "loss", "loss": "win", "tie": "tie"}[outcome])]
    best = int(np.argmax(est))
    worse = {models[j if i == best else i] for (i, j, *_), p in zip(pairs, adj) if best in (i, j) and p < t.alpha}
    ranks = np.mean([np.argsort(np.argsort(-np.array([float(ev.metric(m, k).mean()) for m in models]))) + 1 for k in METRICS if all(ev.metric(m, k) is not None for m in models)], 0)
    bt = _bradley_terry(_wins(_seed_means(ev, models, "ndcg@10")))
    rng = np.random.default_rng(ev.cfg.seed)
    reps = np.stack([_bradley_terry(_wins(_seed_means(ev, models, "ndcg@10"), rng), 60) for _ in range(200)])
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    rows = [(m, float(score[i]), float(bt[i]), float(lo[i]), float(hi[i]), float(ranks[i]), int(m not in worse)) for i, m in enumerate(models)]
    return matrix, rows
