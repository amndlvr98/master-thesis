"""Full-ranking metrics (thesis 7.12), shared by validation (stage 5) and evaluation (stage 6).
The rank of a target is counted among ALL items except those in the user's history; ties get the average rank."""
import numpy as np
import torch
from .progress import bar


@torch.no_grad()
def rank_instances(model, instances, data, dev, batch=64, desc=None):
    """instances: [(user, history, target)] -> 0-based rank of every target (float array)."""
    N, L = data.p.n_items, data.L
    model.eval()
    out = []
    for s in (bar(range(0, len(instances), batch), desc=desc, unit="batch", leave=False) if desc else range(0, len(instances), batch)):
        ch = instances[s:s + batch]
        hist = torch.zeros(len(ch), L, dtype=torch.long)
        for r, (_, h, _) in enumerate(ch):
            hist[r, L - len(h):] = torch.from_numpy(np.asarray(h, dtype=np.int64))
        hist, users = hist.to(dev), torch.tensor([u for u, _, _ in ch], device=dev)
        tgt = torch.tensor([t for _, _, t in ch], device=dev)
        score, _ = model(users, hist, None)                                   # [B, N] over items 1..N
        seen = torch.zeros(len(ch), N + 1, dtype=torch.bool, device=dev).scatter_(1, hist, True)
        score = score.masked_fill(seen[:, 1:], float("-inf"))
        ts = score.gather(1, (tgt - 1)[:, None])
        out.append(((score > ts).sum(1) + ((score == ts).sum(1) - 1) / 2).float().cpu())
    return torch.cat(out).numpy()


def summarize(ranks, ks):
    r = np.asarray(ranks, dtype=np.float64)
    out = {}
    for k in ks:
        hit = r < k
        out[f"ndcg@{k}"] = float(np.where(hit, 1 / np.log2(r + 2), 0.0).mean())
        out[f"recall@{k}"] = float(hit.mean())
    out["mrr"] = float((1 / (r + 1)).mean())
    return out
