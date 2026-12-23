"""Full-ranking metrics (thesis 7.12), shared by validation (stage 5) and evaluation (stage 6).
The rank of a target is counted among ALL items except those in the user's history; ties get the average rank."""
import numpy as np
import torch
from .progress import bar
from .constants import COLD, SEGMENTS, SPARSE_IDS, WARM_IDS, WARM_SEGMENTS


def pad_batch(chunk, L, dev):
    """[(user, history, target)] -> (users [B], left-padded histories [B, L]) tensors."""
    hist = torch.zeros(len(chunk), L, dtype=torch.long)
    for r, (_, h, _) in enumerate(chunk):
        hist[r, L - len(h):] = torch.from_numpy(np.asarray(h, dtype=np.int64))
    return torch.tensor([u for u, _, _ in chunk], device=dev), hist.to(dev)


def _rank(score, tgt, member=None):
    """0-based rank of the target in `score` [B, N] (ties: average). member [B] bool = the target belongs to the item pool the score is restricted to."""
    ts = score.gather(1, (tgt - 1)[:, None])
    return ((score > ts).sum(1) + ((score == ts).sum(1) - (1 if member is None else member.long())) / 2).float().cpu()


@torch.no_grad()
def rank_instances(model, instances, data, dev, batch=64, desc=None, topk=0, pools=None, experts=False, ws=None, temps=None):
    """instances: [(user, history, target)] -> 0-based rank of every target (float array), the user's history excluded.
    topk > 0: also the top-k item ids [n, topk].  pools {name: bool mask over items 1..N}: also the target's rank among that item subset only
    (cold-only pool and warm pool, thesis 6.5; pool size ignores the few history items).  experts: also the rank under each single expert score
    (routing regret, 7.18).  ws: the model has `decomp(users, hist) -> (s0, x)`; ranks for every weight w of s0 + w x from ONE model pass -> {w: ranks}.
    temps: also the target's log-probability under softmax(score / T) over the items outside the history, for every T of the list -> [n, len(temps)].
    Returns ranks, then (in this order) tops, pool ranks, expert ranks, log-probabilities, as far as asked."""
    N, L = data.p.n_items, data.L
    pm = {k: torch.as_tensor(v, device=dev)[None, :] for k, v in (pools or {}).items()}
    model.eval()
    acc = {}
    put = lambda key, v: acc.setdefault(key, []).append(v)
    for s in (bar(range(0, len(instances), batch), desc=desc, unit="batch", leave=False) if desc else range(0, len(instances), batch)):
        ch = instances[s:s + batch]
        users, hist = pad_batch(ch, L, dev)
        tgt = torch.tensor([t for _, _, t in ch], device=dev)
        seen = torch.zeros(len(ch), N + 1, dtype=torch.bool, device=dev).scatter_(1, hist, True)[:, 1:]
        parts = None
        if ws is None:
            score, parts = model(users, hist, None)                           # [B, N] over items 1..N
            scores = {None: score}
        else:
            s0, x = model.decomp(users, hist)
            scores = {w: s0 + w * x for w in ws}
        for w, score in scores.items():
            score = score.masked_fill(seen, float("-inf"))
            put(("r", w), _rank(score, tgt))
            if w is not None:
                continue
            if temps:
                ts = score.gather(1, (tgt - 1)[:, None])
                put("ll", torch.cat([(ts / T - torch.logsumexp(score / T, 1, keepdim=True)) for T in temps], 1).cpu())
            if topk:
                put("top", (score.topk(topk, dim=1).indices + 1).cpu())
            for k, m in pm.items():
                put(("p", k), _rank(score.masked_fill(~m, float("-inf")), tgt, m[0][tgt - 1]))
            if experts and parts is not None and parts.get("S") is not None and len(parts["S"]) > 1:
                for k, sk in zip(model.K, parts["S"]):
                    put(("e", k), _rank(sk.masked_fill(seen, float("-inf")), tgt))
    cat = lambda key: torch.cat(acc[key]).numpy()
    if ws is not None:
        return {w: cat(("r", w)) for w in ws}
    res = [cat(("r", None))]
    if topk:
        res.append(cat("top"))
    if pm:
        res.append({k: cat(("p", k)) for k in pm})
    if experts:
        res.append({k[1]: cat(k) for k in acc if k[0] == "e"})            # {} when the model has a single expert
    if temps:
        res.append(cat("ll"))
    return res[0] if len(res) == 1 else tuple(res)


def summarize(ranks, ks):
    r = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in ks:
        hit = r < k
        out[f"ndcg@{k}"] = float(np.where(hit, 1 / np.log2(r + 2), 0.0).mean())
        out[f"recall@{k}"] = float(hit.mean())
    out["mrr"] = float((1 / (r + 1)).mean())
    return out


# ---------------------------------------------------------------- pure numpy tables (no torch needed)
def segment_masks(seg_ids):
    """Target subsets of thesis 6.3: all, warm (has training interactions), the five segments, and the Sparse aggregate (tail + few + cold)."""
    m = {"all": np.ones(len(seg_ids), bool), "warm": seg_ids != 4}
    m.update({s: seg_ids == k for k, s in enumerate(SEGMENTS)})
    m["sparse"] = np.isin(seg_ids, SPARSE_IDS)
    return m


def per_user(ranks, metric):
    """metric = ndcg@k | recall@k | precision@k | mrr -> per-user values (one target per user: recall@k = HR@k, precision@k = recall@k / k)."""
    r = np.asarray(ranks, dtype=np.float64)
    if metric == "mrr":
        return 1 / (r + 1)
    name, k = metric.split("@")
    k = int(k)
    return {"ndcg": np.where(r < k, 1 / np.log2(r + 2), 0.0), "recall": (r < k).astype(float), "precision": (r < k) / k}[name]


def metric_names(ks):
    return [f"{m}@{k}" for k in ks for m in ("ndcg", "recall", "precision")] + ["mrr"]


def metric_rows(ranks, seg_ids, ks, n_pool=None):
    """-> [(segment, metric, value, n)] for every target subset, plus the mean percentile rank (MPR = rank / pool size; lower is better) when n_pool is given
    and `warm_macro`: the equal-weight mean over Head, Mid, Tail and Few-shot, so the Head cannot dominate (thesis 7.14)."""
    rows = [(seg, name, float(per_user(ranks[m], name).mean()), int(m.sum()))
            for seg, m in segment_masks(seg_ids).items() if m.any() for name in metric_names(ks)]
    rows += [(seg, "mean_log_rank", float(np.log1p(ranks[m]).mean()), int(m.sum())) for seg, m in segment_masks(seg_ids).items() if m.any()]
    if n_pool:
        rows += [(seg, "mpr", float((ranks[m] / n_pool).mean()), int(m.sum())) for seg, m in segment_masks(seg_ids).items() if m.any()]
    by = {(s, m): (v, n) for s, m, v, n in rows}
    for name in dict.fromkeys(m for _, m, _, _ in rows):
        part = [by[(s, name)] for s in WARM_SEGMENTS if (s, name) in by]
        if part:
            rows.append(("warm_macro", name, float(np.mean([v for v, _ in part])), int(sum(n for _, n in part))))
    return rows


def macro_weights(seg_ids):
    """Per-user weights w with mean(w x) = warm-macro mean of x (equal weight for Head, Mid, Tail and Few-shot; Cold users 0): the macro endpoint stays a
    paired per-user quantity, so it can be bootstrapped like any other (thesis 5.4, P3)."""
    w, present = np.zeros(len(seg_ids)), [k for k in WARM_IDS if (seg_ids == k).any()]
    for k in present:
        m = seg_ids == k
        w[m] = len(seg_ids) / (len(present) * m.sum())
    return w


def set_rows(tops, sets, ks):
    """Future-window metrics (thesis 8.4): the targets of a user are a SET of items; Precision@K, Recall@K, MAP@K and NDCG@K of the user's top-K list, averaged over users."""
    rows = []
    for k in ks:
        acc = {"precision": [], "recall": [], "map": [], "ndcg": []}
        for top, items in zip(tops[:, :k], sets):
            target = set(items)
            hit = np.fromiter((i in target for i in top), bool, k)
            ideal = min(len(target), k)
            acc["precision"].append(hit.sum() / k)
            acc["recall"].append(hit.sum() / len(target))
            acc["map"].append(float((np.cumsum(hit) / np.arange(1, k + 1) * hit).sum() / ideal))
            acc["ndcg"].append(float((hit / np.log2(np.arange(k) + 2)).sum() / (1 / np.log2(np.arange(ideal) + 2)).sum()))
        rows += [("all", f"set_{name}@{k}", float(np.mean(v)), len(v)) for name, v in acc.items()]
    return rows


def pool_rows(r_cold, r_warm, seg_ids, ks, n_cold, n_warm):
    """Cold targets ranked among the cold items only (6.5): metrics + MPR -> `cold_rows`; cold-to-warm ranking probability (CWP, 7.14: the share of warm
    candidates a cold target outranks, 0.5 = chance) -> `cwp_rows`."""
    m = seg_ids == COLD
    if not m.any():
        return [], []
    n = int(m.sum())
    cold = [("cold", name, float(per_user(r_cold[m], name).mean()), n) for name in metric_names(ks)] + [("cold", "mpr", float((r_cold[m] / n_cold).mean()), n)]
    return cold, [("cold", "cwp", float((1 - r_warm[m] / n_warm).mean()), n)]


def hit_rows(tops, targets, segment, ks):
    """Sparse precision (share of the Sparse items in the top-k lists that are hits) and sparse hits per 10,000 users (thesis 7.14)."""
    rows = []
    for k in ks:
        t = tops[:, :k]
        sparse = np.isin(segment[t], SPARSE_IDS)
        hits = float(((t == targets[:, None]) & sparse).sum())
        rows += [("all", f"sparse_precision@{k}", hits / max(int(sparse.sum()), 1), len(t)), ("all", f"sparse_hits_per10k@{k}", 1e4 * hits / len(t), len(t))]
    return rows


def exposure_rows(tops, counts, segment, n_items, ks):
    """ARP / coverage / Gini of recommended items and the share of top-k slots per item segment (thesis 7.13)."""
    rows = []
    for k in ks:
        rec = tops[:, :k].ravel()
        c = np.bincount(rec, minlength=n_items + 1)[1:].astype(float)
        cs, n = np.sort(c), len(c)
        gini = float((2 * np.arange(1, n + 1) - n - 1) @ cs / (n * cs.sum())) if cs.sum() > 0 else float("nan")
        rows += [("all", f"arp@{k}", float(counts[rec].mean()), len(tops)), ("all", f"coverage@{k}", float((c > 0).mean()), len(tops)), ("all", f"gini@{k}", gini, len(tops))]
        share = np.bincount(segment[rec], minlength=len(SEGMENTS)) / rec.size
        rows += [(s, f"share@{k}", float(share[i]), len(tops)) for i, s in enumerate(SEGMENTS)]
    return rows
