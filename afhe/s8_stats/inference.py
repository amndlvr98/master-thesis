"""Pure statistics of thesis 7.15: multiplicity corrections and the two-level, item-clustered paired bootstrap."""
import numpy as np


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


def kendall_tau(x, y):
    """Kendall's tau-a of two score vectors over the same objects (no ties expected)."""
    n, s = len(x), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign(x[i] - x[j]) * np.sign(y[i] - y[j])
    return float(s / (n * (n - 1) / 2)) if n > 1 else float("nan")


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
