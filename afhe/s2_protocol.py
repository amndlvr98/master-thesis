"""STAGE 2  PROTOCOL  (thesis 6.2-6.4)
Splits (`protocol.split`) and item segments from TRAINING counts. Stored in `items.role/n_train/segment` and `users.n_train`; `load_protocol` rebuilds the arrays.
  s1  per-user leave-one-out (last item = test, second last = validation) with randomly held-out cold items (test-cold and a disjoint validation-cold set):
      their interactions are removed from training; test-cold items are never validation targets
  s2  organic new-item split: global time cutoffs; items whose first interaction is after the training cutoff are genuinely new (zero training count = Cold)
  s3  the same temporal split without a new-item focus: targets of items unseen at the training cutoff are dropped (leakage sensitivity)
  s4  future-window protocol of the accuracy track (8.4): training = all but the last W + 1 items, validation target = the item before the window, test targets = the
      SET of the last W items (Precision / Recall / MAP / NDCG with set targets); no held-out cold items
  * cold items may appear inside test/validation input histories (represented by text evidence only)"""
import time
from dataclasses import dataclass, replace
import numpy as np
from .config import fingerprint
from .constants import COLD, SEGMENTS, SPARSE_IDS

STAGE = "protocol"
SPARSE = tuple(SEGMENTS[i] for i in SPARSE_IDS)     # the "Sparse" aggregate of thesis 6.3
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
    test_sets: list = None   # split s4 only: the distinct target items of the future window of every test user (test[i] holds the first one)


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


def load_interactions(db):
    """[(user, item, ts)] ordered by user, time, item (the documented tie-break)."""
    return np.array(db.all("SELECT user, item, ts FROM interactions ORDER BY user, ts, item"), dtype=np.int64)


def build_temporal(rows, n_items, L, seg, split, q_val, q_test):
    """Thesis 6.3 S2 / S3. T_val and T_test are quantiles of all interaction times. Training = interactions up to T_val. A user's validation target is the first
    interaction in (T_val, T_test], the test target the first one after T_test; the history is everything the user did before, last L items. Users without
    training interactions are skipped. S3 keeps only targets of items that already existed at T_val; S2 keeps the organic new items (training count 0)."""
    t_val, t_test = np.quantile(rows[:, 2], [q_val, q_test])
    first_seen = np.full(n_items + 1, np.iinfo(np.int64).max)
    np.minimum.at(first_seen, rows[:, 1], rows[:, 2])
    known = (lambda i: True) if split == "s2" else (lambda i: first_seen[i] <= t_val)
    users, start = np.unique(rows[:, 0], return_index=True)
    train, val, test, trs, ucount = [], [], [], [], np.zeros(int(users.max()) + 1, np.int64)
    for u, chunk in zip(users.tolist(), np.split(rows, start[1:])):
        items, t = chunk[:, 1].astype(np.int32), chunk[:, 2]
        tr = items[t <= t_val]
        if len(tr) == 0:
            continue
        trs.append(tr)
        ucount[u] = len(tr)
        if len(tr) >= 2:
            train.append((u, tr))
        v, w = np.where((t > t_val) & (t <= t_test))[0], np.where(t > t_test)[0]
        if len(v) and known(items[v[0]]):
            val.append((u, items[:v[0]][-L:], int(items[v[0]])))
        if len(w) and known(items[w[0]]):
            test.append((u, items[:w[0]][-L:], int(items[w[0]])))
    counts = np.bincount(np.concatenate(trs), minlength=n_items + 1).astype(np.int64)
    return Protocol(int(users.max()), n_items, train, val, test, counts, ucount, segment_ids(counts, seg), np.zeros(n_items + 1, np.int8))


def build_future(seqs, n_items, L, seg, W):
    """S4 (thesis 8.4): the test targets of a user are the distinct items of the last W interactions; training stops before the validation target so that no
    window item is seen. Users with fewer than W + 3 interactions are skipped. test[i] carries the first window item (single-target metrics), test_sets[i] the set."""
    train, val, test, sets, trs, ucount = [], [], [], [], [], np.zeros(max(seqs) + 1, np.int64)
    for u, s in seqs.items():
        if len(s) < W + 3:
            continue
        tr = s[:-(W + 1)]
        trs.append(tr)
        ucount[u] = len(tr)
        if len(tr) >= 2:
            train.append((u, tr))
        val.append((u, tr[-L:], int(s[-(W + 1)])))
        targets = list(dict.fromkeys(int(i) for i in s[-W:]))
        test.append((u, s[:-W][-L:], targets[0]))
        sets.append(targets)
    counts = np.bincount(np.concatenate(trs), minlength=n_items + 1).astype(np.int64)
    return Protocol(len(seqs), n_items, train, val, test, counts, ucount, segment_ids(counts, seg), np.zeros(n_items + 1, np.int8), sets)


def make_protocol(db, cfg, role=None):
    """The protocol of cfg.protocol.split. s1 draws the held-out cold items (or takes `role`, the stored ones); s2 / s3 are deterministic."""
    P, n = cfg.protocol, db.scalar("SELECT MAX(item) FROM items")
    if P.split == "s1":
        role = split_roles(n, P.cold_frac, P.val_cold_frac, cfg.seed) if role is None else role
        return build_protocol(load_sequences(db), role, n, P.max_seq_len, P.segments)
    if P.split == "s4":
        return build_future(load_sequences(db), n, P.max_seq_len, P.segments, P.future_window)
    return build_temporal(load_interactions(db), n, P.max_seq_len, P.segments, P.split, P.val_quantile, P.test_quantile)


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


def with_validation(p):
    """Training data of the refit (thesis 6.3): every user's validation target is appended to the user's training sequence, counts are recomputed. The segments
    stay frozen (defined from the original training counts) and test histories / targets are unchanged. Held-out test-cold items stay cold."""
    target = {u: t for u, _, t in p.val}
    train = [(u, np.append(tr, target[u]).astype(np.int32) if u in target else tr) for u, tr in p.train]
    ucount = p.ucount.copy()
    for u, tr in train:
        ucount[u] = len(tr)
    counts = np.bincount(np.concatenate([tr for _, tr in train]), minlength=p.n_items + 1).astype(np.int64)
    return replace(p, train=train, counts=counts, ucount=ucount)


def subsample_users(p, frac, seed):
    """Data-scale study (thesis 8.7, AO27 / H14): the training sequences of a random `frac` of the users; counts follow, segments stay frozen (defined on the full
    training data) and validation / test are unchanged, so every fraction is evaluated on the same targets."""
    keep = np.random.default_rng(seed).random(len(p.train)) < frac
    train = [x for x, k in zip(p.train, keep) if k]
    return replace(p, train=train, counts=np.bincount(np.concatenate([tr for _, tr in train]), minlength=p.n_items + 1).astype(np.int64))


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
    p = make_protocol(db, cfg, role)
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
    p = make_protocol(db, cfg)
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
            "split": P.split, "natural_cold_items": int(((p.role[1:] == 0) & (items == COLD)).sum()), "thresholds": dict(P.segments),
            "val_cold_targets": int((vseg == COLD).sum()), "val_warm_targets": int((vseg != COLD).sum())}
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
