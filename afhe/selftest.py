"""End-to-end check on synthetic data (no download, seconds): python -m afhe selftest [--keep].
Builds a tiny Amazon-like raw dataset, runs the stages available so far and verifies the protocol invariants."""
import gzip, json, os, shutil, sys, tempfile, time
import numpy as np
from . import config as C
from . import s1_data, s2_protocol, s3_embed
from .db import Db, db_path
from .log import Logger


def make_raw(raw_dir, n_users=400, n_items=240, seed=0):
    os.makedirs(raw_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    cats = ["Laptops", "Mice", "Keyboards", "Monitors", "Cameras", "Phones"]
    item_cat = rng.integers(0, len(cats), n_items)
    pop = 1 / np.arange(1, n_items + 1) ** 0.9
    rng.shuffle(pop)
    reviews = []
    for u in range(n_users):
        fav, t = rng.integers(0, len(cats)), 1_600_000_000_000 + int(rng.integers(0, 10 ** 8))
        w = np.where(item_cat == fav, pop * 8, pop)
        for i in rng.choice(n_items, size=int(rng.integers(6, 18)), replace=False, p=w / w.sum()):
            t += int(rng.integers(10 ** 6, 10 ** 8))
            reviews.append({"user_id": f"U{u:04d}", "parent_asin": f"B{i:05d}", "timestamp": t, "rating": 5})
    with gzip.open(os.path.join(raw_dir, "Electronics.jsonl.gz"), "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in reviews)
    with open(os.path.join(raw_dir, "meta_Electronics.jsonl"), "w") as f:
        for i in range(n_items):
            c = cats[item_cat[i]]
            f.write(json.dumps({"parent_asin": f"B{i:05d}", "title": f"{c} model {i}", "store": f"Brand{i % 7}", "categories": ["Electronics", c],
                                "description": [f"<b>{c}</b> great {c.lower()} number {i}", "fast and light"], "features": ["ignored"], "details": {"x": "ignored"},
                                "average_rating": 4.5, "bought_together": ["B00001"]}) + "\n")


def check(db, cfg):
    k = cfg.data.kcore
    assert db.scalar("SELECT MIN(c) FROM (SELECT COUNT(*) c FROM interactions GROUP BY user)") >= k, "user below k-core"
    assert db.scalar("SELECT MIN(c) FROM (SELECT COUNT(*) c FROM interactions GROUP BY item)") >= k, "item below k-core"
    n = db.scalar("SELECT COUNT(*) FROM items")
    assert db.scalar("SELECT COUNT(*) FROM items WHERE segment IS NULL OR role IS NULL") == 0, "protocol columns missing"
    assert db.scalar("SELECT COUNT(*) FROM items WHERE role!='warm' AND n_train>0") == 0, "held-out item has training interactions"
    assert db.scalar("SELECT COUNT(*) FROM items WHERE role='test_cold'") > 0 and db.scalar("SELECT COUNT(*) FROM items WHERE role='val_cold'") > 0, "no cold items"
    assert db.scalar("SELECT COUNT(*) FROM items WHERE role!='warm' AND segment!='cold'") == 0, "held-out items must be in the cold segment"
    assert "ignored" not in " ".join(r[0] for r in db.all("SELECT text FROM items")), "disallowed metadata field leaked into the item text"
    emb = s3_embed.load_embeddings(db, cfg)
    assert emb.shape[0] == n + 1 and not emb[0].any() and np.isfinite(emb).all(), "embedding table invalid"
    p = s2_protocol.load_protocol(db, cfg)  # re-runs the leakage checks
    return n, p


def run():
    tmp = tempfile.mkdtemp(prefix="afhe_selftest_")
    try:
        t0 = time.time()
        make_raw(os.path.join(tmp, "raw"))
        cfg = C.load(profile="selftest", sets=[f"paths.raw={tmp}/raw", f"paths.cache={tmp}/cache", f"paths.db_dir={tmp}/results"])
        db = Db(db_path(cfg))
        db.save_config(cfg)
        for name, mod in (("data", s1_data), ("protocol", s2_protocol), ("embed", s3_embed)):
            mod.run(cfg, db, Logger(db, name))
        n, p = check(db, cfg)
        s3_embed.run(cfg, db, Logger(db, "embed"))                      # must be skipped (idempotent)
        assert db.stage_done("embed", db.stage_get("embed")["input_hash"]), "stage status lost"
        print(f"\nSELFTEST OK ({time.time() - t0:.1f}s): {n} items, {p.n_users} users, train {len(p.train)} / val {len(p.val)} / test {len(p.test)}, "
              f"{db.scalar('SELECT COUNT(*) FROM log')} log lines in the database")
    except AssertionError as e:
        print(f"\nSELFTEST FAILED: {e}")
        sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
