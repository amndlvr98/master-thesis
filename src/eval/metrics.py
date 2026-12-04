"""Sampled-candidate metrics (positive at cand[:,0]). Leave-one-out => Recall@K == HR@K.
Per segment (head/mid/tail/few/cold of the TARGET item) + ARP/Coverage/segment share of top-K recs.
Sanity check (popularity baseline): python -m src.eval.metrics
"""
import numpy as np, torch
from tqdm import tqdm
from src.data.segments import SEGS


class Evaluator:
    def __init__(self, counts, seg, n_items, k=10):
        self.counts, self.seg, self.n_items, self.k = counts, seg, n_items, k
        self.ranks, self.segt, self.recs = [], [], []

    def update(self, scores, cand, segt):
        s = scores.detach().float().cpu()
        self.ranks.append((s > s[:, :1]).sum(1).numpy())
        self.segt.append(segt.cpu().numpy())
        top = s.topk(self.k, dim=1).indices
        self.recs.append(torch.gather(cand.cpu(), 1, top).numpy())

    def raw(self):
        return {"rank": np.concatenate(self.ranks), "seg": np.concatenate(self.segt)}

    def result(self):
        r, sg, rec = (np.concatenate(x) for x in (self.ranks, self.segt, self.recs))
        k, hit = self.k, r < self.k
        nd = np.where(hit, 1 / np.log2(r + 2), 0.0)
        rr = np.where(hit, 1 / (r + 1), 0.0)
        out = {}
        for name, m in [("all", np.ones(len(r), bool))] + [(n, sg == j) for j, n in enumerate(SEGS)]:
            out[f"ndcg@{k}/{name}"] = float(nd[m].mean()) if m.any() else float("nan")
            out[f"hr@{k}/{name}"] = float(hit[m].mean()) if m.any() else float("nan")
            out[f"mrr@{k}/{name}"] = float(rr[m].mean()) if m.any() else float("nan")
            out[f"n/{name}"] = int(m.sum())
        out[f"arp@{k}"] = float(self.counts[rec].mean())
        out[f"coverage@{k}"] = len(np.unique(rec)) / self.n_items
        c = np.sort(np.bincount(rec.ravel(), minlength=self.n_items + 1)[1:]).astype(float)  # exposure Gini of recommended items
        n_ = len(c)
        out[f"gini@{k}"] = float((2 * np.arange(1, n_ + 1) - n_ - 1) @ c / (n_ * c.sum())) if c.sum() > 0 else float("nan")
        rs = self.seg[rec]
        for j, n in enumerate(SEGS):
            out[f"rec_share/{n}"] = float((rs == j).mean())
        return out


@torch.no_grad()
def evaluate(score_fn, loader, sp, k=10, device="cpu", raw=False, desc=None):
    """score_fn(batch)->[B, 1+n_neg] scores; caller sets model.eval()."""
    ev = Evaluator(sp["counts"], sp["seg"], sp["n_items"], k)
    for b in (tqdm(loader, desc=desc, leave=False) if desc else loader):
        b = {a: v.to(device) for a, v in b.items()}
        ev.update(score_fn(b), b["cand"], b["seg"])
    return (ev.result(), ev.raw()) if raw else ev.result()


def fmt(res, k=10):
    s = " | ".join(f"{n}: N{res[f'ndcg@{k}/{n}']:.4f} H{res[f'hr@{k}/{n}']:.4f} (n={res[f'n/{n}']})"
                   for n in ["all"] + SEGS)
    return s + f" | ARP {res[f'arp@{k}']:.1f} Cov {res[f'coverage@{k}']:.3f}"


if __name__ == "__main__":
    from src.config import load_cfg
    from src.data.loaders import get_loaders
    cfg = load_cfg()
    sp, _, _, te = get_loaders(cfg)
    cnt = torch.tensor(sp["counts"])
    print("popularity baseline:", fmt(evaluate(lambda b: cnt[b["cand"]].float(), te, sp, cfg["eval"]["k"])))
