"""Datasets/loaders. Train: one instance per (user, prefix position), stratified negatives
(uniform over non-cold segments head/mid/tail/few). Eval: pos at cand[:,0] + fixed sampled negatives.
Run smoke check: python -m src.data.loaders
"""
import os, pickle
import numpy as np, torch, yaml
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from src.log import log, step


def load_split(cfg):
    with open(os.path.join(cfg["paths"]["proc"], "split.pkl"), "rb") as f:
        return pickle.load(f)


def pad(seq, L):
    seq = seq[-L:]
    return [0] * (L - len(seq)) + seq


class TrainSet(Dataset):
    def __init__(self, sp, cfg):
        self.L, self.n_neg, self.mode = cfg["data"]["max_seq_len"], cfg["train"]["n_neg"], cfg["train"]["neg_mode"]
        self.rows = [(u, tr[max(0, t - self.L):t], tr[t]) for u, tr in sp["train"] for t in range(1, len(tr))]
        seg = sp["seg"]
        self.pools = [p for p in (np.where(seg[1:] == k)[0] + 1 for k in range(4)) if len(p)]
        self.all = np.concatenate(self.pools)  # all non-cold items
        self.rng = np.random.default_rng(cfg["seed"])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]

    def sample_neg(self, pos):
        B, n = len(pos), self.n_neg
        if self.mode == "uniform":
            neg = self.rng.choice(self.all, (B, n))
        else:  # stratified: pick segment uniformly, then item uniformly inside it
            s = self.rng.integers(0, len(self.pools), (B, n))
            neg = np.empty((B, n), dtype=np.int64)
            for k, p in enumerate(self.pools):
                m = s == k
                neg[m] = p[self.rng.integers(0, len(p), int(m.sum()))]
        bad = neg == pos[:, None]
        neg[bad] = self.rng.choice(self.all, int(bad.sum()))
        return neg

    def collate(self, b):
        u, h, p = zip(*b)
        pos = np.array(p, dtype=np.int64)
        return {"u": torch.tensor(u), "hist": torch.tensor([pad(x, self.L) for x in h]),
                "pos": torch.from_numpy(pos), "neg": torch.from_numpy(self.sample_neg(pos))}


class EvalSet(Dataset):
    def __init__(self, sp, split, cfg):
        self.L, n, N = cfg["data"]["max_seq_len"], cfg["eval"]["n_neg_eval"], sp["n_items"]
        self.rows, self.seg = sp[split], sp["seg"]
        assert N > n + max(len(h) for _, h, _ in self.rows) + 1, "too few items for n_neg_eval"
        rng = np.random.default_rng(cfg["seed"] + (1 if split == "val" else 2))
        self.cand = np.empty((len(self.rows), n + 1), dtype=np.int64)
        for r, (_, h, t) in enumerate(tqdm(self.rows, desc=f"eval candidates ({split})", leave=False, mininterval=2)):
            seen, neg = set(h) | {t}, []
            while len(neg) < n:
                neg = list(dict.fromkeys(neg + [x for x in rng.integers(1, N + 1, 2 * n).tolist() if x not in seen]))
            self.cand[r] = [t] + neg[:n]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        u, h, t = self.rows[i]
        return {"u": u, "hist": np.array(pad(h, self.L), dtype=np.int64), "cand": self.cand[i], "seg": int(self.seg[t])}


def get_loaders(cfg):
    with step("load split + build train/val/test datasets"):
        sp, eb = load_split(cfg), cfg.get("hw", {}).get("eval_batch_size", 512)
        tr = TrainSet(sp, cfg)
        va, te = EvalSet(sp, "val", cfg), EvalSet(sp, "test", cfg)
        log(f"  users={sp['n_users']:,} items={sp['n_items']:,} train instances={len(tr):,} val={len(va):,} test={len(te):,}")
    dl = lambda ds, **k: DataLoader(ds, **k)
    return (sp, dl(tr, batch_size=cfg["train"]["batch_size"], shuffle=True, collate_fn=tr.collate),
            dl(va, batch_size=eb), dl(te, batch_size=eb))


if __name__ == "__main__":
    from src.config import load_cfg
    cfg = load_cfg()
    sp, tr, va, te = get_loaders(cfg)
    for name, dl in (("train", tr), ("val", va), ("test", te)):
        b = next(iter(dl))
        print(name, len(dl.dataset), {k: tuple(v.shape) for k, v in b.items()})
