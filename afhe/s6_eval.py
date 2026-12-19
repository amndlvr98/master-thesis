"""STAGE 6  EVAL  (thesis 7.12-7.13)
Full ranking of every test target over ALL items (history excluded, no sampled negatives) for every final run. Stored per run: the ranks
(table `ranks`, aligned with the stored test-user indices; splits `test` = full catalog, `test@cold` = cold-only pool, `test@S|Q|C` = single-expert ranks)
and metrics per target subset (all, warm, warm_macro, five segments, sparse) in `metrics`: NDCG / Recall / Precision @k, MRR, MPR, CWP, sparse
precision / hits, plus ARP, coverage, Gini and segment exposure shares of the top-k lists; the cold-only pool has its own split `test_coldpool`."""
import time
import numpy as np
from .compute import pick_device
from .config import fingerprint
from .data import load_data
from .db import to_blob
from .metrics import exposure_rows, hit_rows, metric_rows, pool_rows, rank_instances
from .progress import bar, fmt_time
from .s5_train import restore


def test_subset(data, cfg):
    n = len(data.p.test)
    k = cfg.eval.n_test_users
    return np.arange(n) if not k or k >= n else np.sort(np.random.default_rng(cfg.seed).choice(n, k, replace=False))


def run(cfg, db, log, force=False):
    t0, data, dev = time.time(), load_data(db, cfg), pick_device(cfg, log)
    idx, ks = test_subset(data, cfg), cfg.eval.ks
    test = [data.p.test[i] for i in idx]
    tgt = np.array([t for _, _, t in test])
    seg = data.p.segment[tgt]
    pools = {"cold": data.p.counts[1:] == 0, "warm": data.p.counts[1:] > 0}
    n_cold, n_warm = int(pools["cold"].sum()), int(pools["warm"].sum())
    runs = db.all("SELECT id, variant, seed FROM runs WHERE kind='final' AND status='done' AND data_id=? ORDER BY id", (data.id,))
    todo = [r for r in runs if force or not db.scalar("SELECT 1 FROM metrics WHERE run_id=? AND split='test' LIMIT 1", (r["id"],))]
    assert runs, "no final runs; run:  python -m afhe train"
    pb = bar(total=len(todo), desc="eval", unit="run")
    for r in todo:
        model, _ = restore(db, r["id"], data, dev)
        e0 = time.time()
        ranks, tops, pr, ex = rank_instances(model, test, data, dev, cfg.eval.batch_users, desc=f"{r['variant']} s{r['seed']}", topk=max(ks), pools=pools, experts=True)
        cold_rows, cwp_rows = pool_rows(pr["cold"], pr["warm"], seg, ks, n_cold, n_warm)
        rows = (metric_rows(ranks, seg, ks, data.p.n_items) + exposure_rows(tops, data.p.counts, data.p.segment, data.p.n_items, ks)
                + hit_rows(tops, tgt, data.p.segment, ks) + cwp_rows)
        with db.tx():
            db.run("DELETE FROM metrics WHERE run_id=? AND split IN ('test', 'test_coldpool')", (r["id"],))
            db.run("DELETE FROM ranks WHERE run_id=? AND split LIKE 'test%'", (r["id"],))
            db.many("INSERT INTO ranks(run_id, split, idx, ranks) VALUES (?,?,?,?)",
                    [(r["id"], s, to_blob(idx.astype(np.int32)), to_blob(x.astype(np.float32))) for s, x in
                     [("test", ranks), ("test@cold", pr["cold"]), *((f"test@{k}", x) for k, x in ex.items())]])
            db.many("INSERT INTO metrics(run_id, split, segment, metric, value, n) VALUES (?,?,?,?,?,?)",
                    [(r["id"], "test", *x) for x in rows] + [(r["id"], "test_coldpool", *x) for x in cold_rows])
        v = {(s, m): x for s, m, x, _ in rows}
        pb.update(1)
        log.info(f"{r['variant']} s{r['seed']}: NDCG@10 all {v[('all', 'ndcg@10')]:.4f} sparse {v.get(('sparse', 'ndcg@10'), float('nan')):.4f} "
                 f"cold {v.get(('cold', 'ndcg@10'), float('nan')):.4f} | {fmt_time(time.time() - e0)}")
    pb.close()
    db.stage_finish("eval", fingerprint(cfg, "eval", extra=[data.id]), time.time() - t0, {"runs_evaluated": len(todo), "runs_total": len(runs), "test_users": len(idx), "ks": list(ks)})
    log.info(f"evaluation finished: {len(todo)} runs in {fmt_time(time.time() - t0)} ({len(idx):,} test users, {data.p.n_items:,} items)")
