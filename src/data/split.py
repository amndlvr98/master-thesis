"""Leave-one-out split + cold items + segments -> data/proc/split.pkl
Per user (time-sorted): last = test, second last = val, rest = train.
cold_item_frac of items are removed from ALL training/history data (true cold-start).
Run: python -m src.data.split
"""
import argparse, os, pickle
from tqdm import tqdm
from src.log import log, setup, step
from src.config import add_args, from_args
import numpy as np, pandas as pd, yaml
from .segments import SEGS, assign


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    cfg = from_args(a)
    setup("split", cfg)
    P, D, S = cfg["paths"], cfg["data"], cfg["segments"]
    log(f"profile={cfg['profile']} proc={P['proc']} cold_item_frac={D['cold_item_frac']} max_seq_len={D['max_seq_len']} segments={S}")
    with step("load interactions"):
        df = pd.read_csv(os.path.join(P["proc"], "interactions.csv"))
        n_users, n_items = int(df.u.max()), int(df.i.max())
        log(f"  users={n_users:,} items={n_items:,} interactions={len(df):,}")
    rng = np.random.default_rng(cfg["seed"])
    cold = set(rng.choice(np.arange(1, n_items + 1), int(n_items * D["cold_item_frac"]),
                          replace=False).tolist())
    L = D["max_seq_len"]
    train, val, test = [], [], []
    counts = np.zeros(n_items + 1, dtype=np.int64)
    with step(f"leave-one-out split ({len(cold):,} cold items held out)"):
        for u, g in tqdm(df.groupby("u", sort=False), total=n_users, desc="split users", leave=False, mininterval=2):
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
    with step("segments + save split.pkl"):
        seg = assign(counts, S["few_max"], S["tail_max"], S["mid_max"])
        out = dict(train=train, val=val, test=test, counts=counts, seg=seg,
                   cold_items=sorted(cold), n_users=n_users, n_items=n_items)
        with open(os.path.join(P["proc"], "split.pkl"), "wb") as f:
            pickle.dump(out, f)
    log(f"DONE users={n_users} items={n_items} train={len(train)} val={len(val)} test={len(test)} cold_items={len(cold)}")
    items = seg[1:]
    tseg = np.array([seg[t] for _, _, t in test])
    for k, name in enumerate(SEGS):
        log(f"  {name:5s} items={int((items == k).sum()):7d} test_targets={int((tseg == k).sum()):7d}")

if __name__ == "__main__":
    main()
