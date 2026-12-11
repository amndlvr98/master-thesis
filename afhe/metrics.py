"""Full-ranking metrics (thesis 7.12), shared by validation (stage 5) and evaluation (stage 6).
The rank of a target is counted among ALL items except those in the user's history; ties get the average rank."""
import numpy as np
import torch
from .progress import bar
from .s2_protocol import SEGMENTS


def pad_batch(chunk, L, dev):
    """[(user, history, target)] -> (users [B], left-padded histories [B, L]) tensors."""
    hist = torch.zeros(len(chunk), L, dtype=torch.long)
    for r, (_, h, _) in enumerate(chunk):
        hist[r, L - len(h):] = torch.from_numpy(np.asarray(h, dtype=np.int64))
    return torch.tensor([u for u, _, _ in chunk], device=dev), hist.to(dev)


@torch.no_grad()
def rank_instances(model, instances, data, dev, batch=64, desc=None, topk=0):
    """instances: [(user, history, target)] -> 0-based rank of every target (float array); with topk > 0 also the top-k item ids [n, topk]."""
    N, L = data.p.n_items, data.L
    model.eval()
    out, tops = [], []
    for s in (bar(range(0, len(instances), batch), desc=desc, unit="batch", leave=False) if desc else range(0, len(instances), batch)):
        ch = instances[s:s + batch]
        users, hist = pad_batch(ch, L, dev)
        tgt = torch.tensor([t for _, _, t in ch], device=dev)
        score, _ = model(users, hist, None)                                   # [B, N] over items 1..N
        seen = torch.zeros(len(ch), N + 1, dtype=torch.bool, device=dev).scatter_(1, hist, True)
        score = score.masked_fill(seen[:, 1:], float("-inf"))
        ts = score.gather(1, (tgt - 1)[:, None])
        out.append(((score > ts).sum(1) + ((score == ts).sum(1) - 1) / 2).float().cpu())
        if topk:
            tops.append((score.topk(topk, dim=1).indices + 1).cpu())
    ranks = torch.cat(out).numpy()
    return (ranks, torch.cat(tops).numpy()) if topk else ranks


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
    m["sparse"] = np.isin(seg_ids, (2, 3, 4))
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


def metric_rows(ranks, seg_ids, ks):
    """-> [(segment, metric, value, n)] for every target subset."""
    return [(seg, name, float(per_user(ranks[m], name).mean()), int(m.sum()))
            for seg, m in segment_masks(seg_ids).items() if m.any() for name in metric_names(ks)]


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
