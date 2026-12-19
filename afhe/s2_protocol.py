"""STAGE 2  PROTOCOL  (thesis 6.2-6.4)
Leave-one-out split per user (last item = test, second last = validation), held-out cold items (test-cold and a disjoint validation-cold
set), item segments from TRAINING counts. Stored in `items.role/n_train/segment` and `users.n_train`; `load_protocol` rebuilds the arrays.
  * test-cold / val-cold items: their interactions are removed from training; test-cold items are never validation targets
  * cold items may appear inside test/validation input histories (represented by text evidence only)"""
import time
from dataclasses import dataclass
import numpy as np
from .config import fingerprint

STAGE = "protocol"
SEGMENTS = ("head", "mid", "tail", "few", "cold")  # ids 0..4 (cold = no training interactions)
SPARSE = ("tail", "few", "cold")                    # the "Sparse" aggregate of thesis 6.3
ROLES = ("warm", "test_cold", "val_cold")           # ids 0..2


@dataclass
class Protocol:
    n_users: int
    n_items: int
    train: list        # [(user, items)]  chronological, cold items removed
    val: list          # [(user, history, target)]
    test: list         # [(user, history, target)]
    counts: np.ndarray   # training interactions per item (index 0 = padding)
    ucount: np.ndarray   # training interactions per user
    segment: np.ndarray  # int8 segment id per item
    role: np.ndarray     # int8 role id per item


def split_roles(n_items, cold_frac, val_cold_frac, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(1, n_items + 1))
    nt, nv = int(round(n_items * cold_frac)), int(round(n_items * val_cold_frac))
    role = np.zeros(n_items + 1, np.int8)
    role[perm[:nt]], role[perm[nt:nt + nv]] = 1, 2
    return role


def segment_ids(counts, seg):
    """Thesis 6.4, from TRAINING counts: cold n=0 | few 1 <= n <= few_max | Head = smallest set of top items covering `head_mass` of the training
    interaction mass | Mid = the next `mid_mass` | Tail = the rest. mode 'count' = absolute thresholds (the sensitivity analysis)."""
    if seg.mode == "count":
        ids = np.zeros(len(counts), np.int8)
        ids[counts <= seg.mid_max], ids[counts <= seg.tail_max] = 1, 2
    else:
        order = np.argsort(-counts, kind="stable")
        before = (np.cumsum(counts[order]) - counts[order]) / max(int(counts.sum()), 1)   # mass held by the items ranked above
        ids = np.full(len(counts), 2, np.int8)
        ids[order[before < seg.head_mass + seg.mid_mass]], ids[order[before < seg.head_mass]] = 1, 0
    ids[counts <= seg.few_max], ids[counts == 0] = 3, 4
    return ids


def load_sequences(db):
    rows = np.array(db.all("SELECT user, item FROM interactions ORDER BY user, ts, item"), dtype=np.int64)
    users, start = np.unique(rows[:, 0], return_index=True)
    return dict(zip(users.tolist(), np.split(rows[:, 1].astype(np.int32), start[1:])))


def build_protocol(seqs, role, n_items, L, seg):
    train, val, test, trs, ucount = [], [], [], [], np.zeros(max(seqs) + 1, np.int64)
    for u, s in seqs.items():
        if len(s) < 3:
            continue
        tr = s[:-2][role[s[:-2]] == 0]
        trs.append(tr)
        ucount[u] = len(tr)
        if len(tr) >= 2:
            train.append((u, tr))
        if role[s[-2]] != 1:                       # test-cold items are never validation targets
            val.append((u, s[:-2][-L:], int(s[-2])))
        test.append((u, s[:-1][-L:], int(s[-1])))
    counts = np.bincount(np.concatenate(trs), minlength=n_items + 1).astype(np.int64)
    return Protocol(len(seqs), n_items, train, val, test, counts, ucount, segment_ids(counts, seg), role)


def verify(p):
    """Leakage checks (fail fast)."""
    assert all((p.role[s] == 0).all() for _, s in p.train), "cold item found in a training sequence"
    assert all(p.role[t] != 1 for _, _, t in p.val), "test-cold item used as validation target"
    assert (p.counts[p.role[1:].nonzero()[0] + 1] == 0).all(), "held-out item has training interactions"
    assert len(p.test) > 0 and len(p.train) > 0, "empty split"


def load_protocol(db, cfg):
    n = db.scalar("SELECT MAX(item) FROM items")
    role = np.zeros(n + 1, np.int8)
    for item, r in db.all("SELECT item, role FROM items"):
        role[item] = ROLES.index(r)
    p = build_protocol(load_sequences(db), role, n, cfg.protocol.max_seq_len, cfg.protocol.segments)
    verify(p)
    return p


def run(cfg, db, log, force=False):
    d = db.stage_get("data")
    assert d and d["status"] == "done", "run stage 1 first:  python -m afhe data"
    h = fingerprint(cfg, "protocol", extra=d["input_hash"])
    if not force and db.stage_done(STAGE, h):
        return log.info("up to date, skipped (--force to redo)")
    t0 = time.time()
    P = cfg.protocol
    n = db.scalar("SELECT MAX(item) FROM items")
    p = build_protocol(load_sequences(db), split_roles(n, P.cold_frac, P.val_cold_frac, cfg.seed), n, P.max_seq_len, P.segments)
    verify(p)
    with db.tx():
        db.many("UPDATE items SET role=?, n_train=?, segment=? WHERE item=?",
                [(ROLES[p.role[i]], int(p.counts[i]), SEGMENTS[p.segment[i]], i) for i in range(1, n + 1)])
        db.many("UPDATE users SET n_train=? WHERE user=?", [(int(p.ucount[u]), u) for u in range(1, p.n_users + 1)])
    items, tseg = p.segment[1:], p.segment[[t for _, _, t in p.test]]
    vseg = p.segment[[t for _, _, t in p.val]]
    seg = {s: {"items": int((items == k).sum()), "item_pct": round(100 * float((items == k).mean()), 1),
               "test_targets": int((tseg == k).sum()), "test_pct": round(100 * float((tseg == k).mean()), 1),
               "val_targets": int((vseg == k).sum())} for k, s in enumerate(SEGMENTS)}
    sparse = int(sum(seg[s]["test_targets"] for s in SPARSE))
    info = {"train_users": len(p.train), "val_instances": len(p.val), "test_instances": len(p.test), "segments": seg,
            "sparse_test_targets": sparse, "sparse_test_pct": round(100 * sparse / len(p.test), 1),
            "test_cold_items": int((p.role == 1).sum()), "val_cold_items": int((p.role == 2).sum()),
            "natural_cold_items": int(((p.role[1:] == 0) & (items == 4)).sum()), "thresholds": dict(P.segments),
            "val_cold_targets": int((vseg == 4).sum()), "val_warm_targets": int((vseg != 4).sum())}
    db.stage_finish(STAGE, h, time.time() - t0, info)
    log.info(f"train users={len(p.train):,} val={len(p.val):,} test={len(p.test):,} | cold items: test {info['test_cold_items']}, val {info['val_cold_items']}, "
             f"natural {info['natural_cold_items']}")
    for s in SEGMENTS:
        x = seg[s]
        log.info(f"  {s:5s} items {x['items']:6,} ({x['item_pct']:4.1f}%)  test targets {x['test_targets']:6,} ({x['test_pct']:4.1f}%)  val targets {x['val_targets']:6,}")
    log.info(f"  sparse (tail+few+cold) test targets: {sparse:,} ({info['sparse_test_pct']}%)")
    small = [s for s in SEGMENTS if seg[s]["items"] < P.min_items or seg[s]["test_targets"] < P.min_targets]
    if small:  # thesis 6.4: a segment needs enough items and targets for its own intervals; otherwise enlarge the sample or merge segments
        log.warn(f"segments {small} have fewer than {P.min_items} items or {P.min_targets} test targets: per-segment results are noisy (more users, or protocol.segments)")
