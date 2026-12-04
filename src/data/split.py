"""Leave-one-out split + cold items + segments -> data/proc/split.pkl
Per user (time-sorted): last = test, second last = val, rest = train.
cold_item_frac of items are removed from ALL training/history data (true cold-start).
Run: python -m src.data.split
"""
import argparse, os, pickle
import numpy as np, pandas as pd, yaml
from .segments import SEGS, assign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    P, D, S = cfg["paths"], cfg["data"], cfg["segments"]
    df = pd.read_csv(os.path.join(P["proc"], "interactions.csv"))
    n_users, n_items = int(df.u.max()), int(df.i.max())
    rng = np.random.default_rng(cfg["seed"])
    cold = set(rng.choice(np.arange(1, n_items + 1), int(n_items * D["cold_item_frac"]),
                          replace=False).tolist())
    L = D["max_seq_len"]
    train, val, test = [], [], []
    counts = np.zeros(n_items + 1, dtype=np.int64)
    for u, g in df.groupby("u", sort=False):
        s, u = g.i.tolist(), int(u)
        if len(s) < 3:
            continue
        tr = [x for x in s[:-2] if x not in cold]
        v, t = s[-2], s[-1]
        for x in tr:
            counts[x] += 1
        if tr:
            train.append((u, tr))
            if v not in cold:
                val.append((u, tr[-L:], v))
        hist = (tr + ([v] if v not in cold else []))[-L:]
        if hist:
            test.append((u, hist, t))
    seg = assign(counts, S["few_max"], S["tail_max"], S["mid_max"])
    out = dict(train=train, val=val, test=test, counts=counts, seg=seg,
               cold_items=sorted(cold), n_users=n_users, n_items=n_items)
    with open(os.path.join(P["proc"], "split.pkl"), "wb") as f:
        pickle.dump(out, f)
    print(f"users={n_users} items={n_items} train={len(train)} val={len(val)} test={len(test)} cold_items={len(cold)}")
    items = seg[1:]
    tseg = np.array([seg[t] for _, _, t in test])
    for k, name in enumerate(SEGS):
        print(f"{name:5s} items={int((items == k).sum()):7d} test_targets={int((tseg == k).sum()):7d}")


if __name__ == "__main__":
    main()
