"""End-to-end check on synthetic data (no download, seconds): python -m afhe selftest [--keep].
Builds a tiny Amazon-like raw dataset, runs the stages available so far and verifies the protocol invariants."""
import gzip, json, os, shutil, sys, tempfile, time, types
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


VARIANTS = ["popularity", "knn", "prior", "gru4rec", "sasrec", "sasrec_text", "lightgcn", "content_only", "concat_fusion", "f2_additive", "f4_concat_avail", "proto",
            "afhe", "g1_unmasked", "g2_count_gate", "g3_rule_gate", "g4_fixed_weights", "g5_insample_gate", "f6_user_gate", "f13_stacking", "f14_rrf", "r1_id_only",
            "r2_hard_switch", "e1_no_semantic", "e3_no_graph", "e4_no_prior", "e5_standard_graph", "afhe_acc", "acc_no_text", "acc_equal_gate", "ao8_global_weights",
            "ao14_staged", "ao19_cosine", "ao20_free_bias", "ao20_count_prior", "r3_fixed_kappa", "r5_cold_drop", "r5_cold_unknown", "pr2_prior_no_content",
            "g6_random_mask", "g11_text_summary", "l1_sasrec_logq", "f12_poe", "f15_hard_routing", "f1_concat_no_graph", "f9_concat_dropout", "f3_gated_sum",
            "e7_only_graph", "afhe_frac50", "concat_frac25", "f1_concat_only_text", "coldgen", "tailctx", "unisrec_style_text", "unisrec_style_id",
            "ao6_acc_prior", "ao9_acc_content_gate", "ao11_acc_stop_grad", "ao12_acc_prob_mixture", "ao16_acc_dropout30", "ao18_acc_bpr", "ao18_acc_label_smoothing",
            "ao25_early_fusion_only", "ao26_no_whiten", "ao24_layers0"]


def resume_gate(db, cfg_of, data):
    """A crash in the middle of gate training costs at most `fuse.checkpoint_every` batches: crash the gate on purpose, restart with the same key and compare the result with an
    uninterrupted run (the expert nets are restored from their finished checkpoints, the gate continues at the saved batch)."""
    from . import s5_fuse as gate_stage
    from .checkpoint import Checkpoints
    c = cfg_of("afhe")
    clean = gate_stage.fit_staged(c, data, "cpu", 7, None, "", db, "gate-resume-clean")[1]["val_warm"]
    real, calls = gate_stage._loss, [0]

    def crash(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 5:
            raise KeyboardInterrupt("simulated crash")
        return real(*args, **kwargs)
    gate_stage._loss = crash
    try:
        try:
            gate_stage.fit_staged(c, data, "cpu", 7, None, "", db, "gate-resume-crash")
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("the simulated crash did not happen: the gate trained on fewer than 5 batches")
    finally:
        gate_stage._loss = real
    saved = Checkpoints(db, "gate-resume-crash/gate/cv0").load()
    assert saved is not None and (saved["ep"], saved["batch"]) == (1, c.fuse.checkpoint_every), "the interrupted gate step left no mid-epoch checkpoint"
    assert Checkpoints(db, "gate-resume-crash/base").load()["ep"] >= 1, "the finished expert step left no checkpoint"
    resumed = gate_stage.fit_staged(c, data, "cpu", 7, None, "", db, "gate-resume-crash")[1]["val_warm"]
    assert abs(resumed - clean) < 1e-4, f"resumed gate training differs from an uninterrupted run ({resumed} vs {clean})"
    for key in ("gate-resume-clean", "gate-resume-crash"):
        Checkpoints(db, key).drop()
    assert db.scalar("SELECT COUNT(*) FROM ckpt WHERE key LIKE 'gate-resume-%'") == 0, "checkpoints were not dropped with their prefix"


def models(db, cfg, sets):
    """Stages 4-5: tune AFHE (2 trials), train one run of every model family / ablation (staged ones with cross-fitted gates), check storage and restore."""
    from . import s5_train as S
    from .data import load_data
    cfg_of, data, quiet = (lambda v: C.load(profile="selftest", variant=v, sets=sets)), load_data(db, cfg), (lambda s: Logger(db, s, quiet=True))
    t0 = time.time()
    S.tune(cfg, cfg_of, db, quiet("tune"), data, ["afhe"])
    S.train(cfg, cfg_of, db, quiet("train"), data, VARIANTS, cfg.train.seeds)
    rows = db.all("SELECT variant, val_warm, val_cold, n_params, best_epoch FROM runs WHERE kind='final' ORDER BY id")
    assert {r["variant"] for r in rows} == set(VARIANTS), "a variant has no final run"
    assert all(np.isfinite(r["val_warm"]) and np.isfinite(r["val_cold"]) for r in rows), "non-finite validation score"
    assert db.scalar("SELECT COUNT(*) FROM models") == sum(1 for r in rows if r["n_params"]), "stored model weights missing"
    for v in ("afhe", "f13_stacking", "proto", "afhe_acc"):  # a stored model (staged: experts + gate + reliability tables) must reproduce its validation score
        rid = db.scalar("SELECT id FROM runs WHERE variant=? AND kind='final'", (v,))
        model, c = S.restore(db, rid, data)
        got, want = S._val(model, data, c, "cpu")["warm"], db.scalar("SELECT val_warm FROM runs WHERE id=?", (rid,))
        assert abs(got - want) < 1e-6, f"{v}: restored model differs from the trained one ({got} vs {want})"
    from .cli import make_spawn
    n = S.train(cfg, cfg_of, db, quiet("train"), data, ["gru4rec"], [2], spawn=make_spawn(types.SimpleNamespace(config=C.CONFIG_PATH, profile="selftest", set=sets)))
    assert n == 1 and db.scalar("SELECT COUNT(*) FROM runs WHERE variant='gru4rec' AND seed=2 AND kind='final'") == 1, "isolated worker process did not store its run"
    resume_gate(db, cfg_of, data)
    c1, c2 = C.load(profile="selftest", variant="sasrec", sets=sets + ["train.epochs=1"]), C.load(profile="selftest", variant="sasrec", sets=sets + ["train.epochs=2"])
    _, i1 = S.fit(c1, data, "cpu", 1, db=db, key="resume-test")
    _, i2 = S.fit(c2, data, "cpu", 1, db=db, key="resume-test")
    assert len(i1["history"]) == 1 and len(i2["history"]) == 2 and i2["history"][0] == i1["history"][0], "epoch checkpoint did not resume"
    db.run("DELETE FROM ckpt")
    db.commit()
    assert db.scalar("SELECT COUNT(*) FROM ckpt") == 0
    for r in rows:
        print(f"  {r['variant']:17s} params {r['n_params']:>7,}  best epoch {r['best_epoch']}  val {cfg.train.select}@{cfg.train.select_k} warm {r['val_warm']:.4f} cold {r['val_cold']:.4f}")
    print(f"  models trained and restored in {time.time() - t0:.0f}s")


def post(db, cfg):
    """Stages 6-8 on the trained synthetic runs: evaluation, gate analysis + efficiency, statistics."""
    from . import s6_eval, s7_analyze, s8_stats
    q = lambda s: Logger(db, s, quiet=True)
    s6_eval.run(cfg, db, q("eval"))
    s7_analyze.run(cfg, db, q("analyze"))
    s8_stats.run(cfg, db, q("stats"))
    from . import diagnose
    diagnose.run(cfg, db, q("diagnose"))
    n_runs = db.scalar("SELECT COUNT(*) FROM runs WHERE kind='final'")
    assert {"D1", "D2", "D4", "D5", "D6"} <= {x[0] for x in db.all("SELECT DISTINCT step FROM diagnostics")}, "diagnostic phase wrote no rows"
    assert db.scalar("SELECT COUNT(DISTINCT run_id) FROM ranks") == n_runs, "ranks missing for some runs"
    assert db.scalar("SELECT COUNT(DISTINCT run_id) FROM ranks WHERE split='test@cold'") == n_runs, "cold-pool ranks missing for some runs"
    assert db.scalar("SELECT COUNT(*) FROM metrics WHERE split='test' AND segment='warm_macro' AND metric='ndcg@10'") == n_runs, "warm-macro NDCG missing"
    assert db.scalar("SELECT COUNT(*) FROM metrics WHERE split='test' AND segment='all' AND metric='mpr'") == n_runs, "mean percentile rank missing"
    assert db.scalar("SELECT COUNT(*) FROM metrics WHERE split='test' AND metric='sparse_precision@10'") == n_runs, "sparse precision missing"
    staged = sum(1 for v in VARIANTS if C.load(profile="selftest", variant=v).train.scheme == "staged")
    assert db.scalar("SELECT COUNT(*) FROM operating WHERE view=''") == staged, "operating point missing for some staged runs"
    got = {x[0] for x in db.all("SELECT DISTINCT r.variant FROM operating o JOIN runs r ON r.id = o.run_id WHERE o.view='p'")}   # a variant can have several final runs
    assert got == set(cfg.eval.adjust.p), f"+P views missing: expected {sorted(cfg.eval.adjust.p)}, got {sorted(got)}"
    assert db.scalar("SELECT COUNT(*) FROM frontier WHERE view='' AND split='test'") > 0, "no frontier rows"
    assert db.scalar("SELECT COUNT(DISTINCT run_id) FROM ranks WHERE split='val'") >= n_runs, "validation ranks missing"
    assert db.scalar("SELECT COUNT(*) FROM refit_models") == n_runs, "refit models missing (train.refit)"
    assert db.scalar("SELECT COUNT(*) FROM routing") > 0 and db.scalar("SELECT COUNT(*) FROM knockout") > 0, "routing / knock-out analyses missing"
    assert db.scalar("SELECT COUNT(*) FROM degradation") > 0 and db.scalar("SELECT COUNT(*) FROM shrinkage") > 0, "text degradation / shrinkage missing"
    assert db.scalar("SELECT COUNT(*) FROM taxonomy") > 0, "error taxonomy missing"
    assert db.scalar("SELECT COUNT(*) FROM winmatrix") > 0 and db.scalar("SELECT COUNT(*) FROM tournament WHERE top_tier=1") > 0, "accuracy tournament missing"
    assert db.scalar("SELECT COUNT(*) FROM gate WHERE grp='segment'") > 0, "no gate statistics"
    assert db.scalar("SELECT COUNT(*) FROM efficiency") == len(VARIANTS), "efficiency missing for some variants"
    assert db.scalar("SELECT COUNT(*) FROM hypotheses") == 23, "hypotheses missing"
    assert db.scalar("SELECT COUNT(*) FROM dominance") > 0 and db.scalar("SELECT COUNT(*) FROM strata") > 0, "dominance / strata missing"
    assert all(0 <= r[0] <= 1 for r in db.all("SELECT p_holm FROM tests WHERE p_holm IS NOT NULL")), "invalid Holm p-value"
    assert db.scalar("SELECT COUNT(*) FROM tests WHERE endpoint IN ('P1','P2','P3','P4','ACC1','ACC3')") == 7, "primary / accuracy endpoints missing"
    print("  test-set NDCG@10 (synthetic data, meaningless values - only the pipeline is checked):")
    for r in db.all("SELECT r.variant, m1.value AS a, m2.value AS s FROM runs r JOIN metrics m1 ON m1.run_id = r.id AND m1.segment='all' AND m1.metric='ndcg@10' "
                    "LEFT JOIN metrics m2 ON m2.run_id = r.id AND m2.segment='sparse' AND m2.metric='ndcg@10' WHERE r.kind='final' ORDER BY r.id"):
        print(f"    {r['variant']:17s} all {r['a']:.4f}  sparse {r['s'] if r['s'] is not None else float('nan'):.4f}")


def run():
    os.environ["AFHE_NO_BAR"] = "1"
    tmp = tempfile.mkdtemp(prefix="afhe_selftest_")
    try:
        t0 = time.time()
        make_raw(os.path.join(tmp, "raw"))
        sets = [f"paths.raw={tmp}/raw", f"paths.cache={tmp}/cache", f"paths.db_dir={tmp}/results"]
        cfg = C.load(profile="selftest", sets=sets)
        db = Db(db_path(cfg))
        db.save_config(cfg)
        for name, mod in (("data", s1_data), ("protocol", s2_protocol), ("embed", s3_embed)):
            mod.run(cfg, db, Logger(db, name))
        n, p = check(db, cfg)
        s3_embed.run(cfg, db, Logger(db, "embed"))                      # must be skipped (idempotent)
        assert db.stage_done("embed", db.stage_get("embed")["input_hash"]), "stage status lost"
        try:
            models(db, cfg, sets)
            post(db, cfg)
        except ImportError:
            print("  torch not installed: model checks skipped")
        print(f"\nSELFTEST OK ({time.time() - t0:.1f}s): {n} items, {p.n_users} users, train {len(p.train)} / val {len(p.val)} / test {len(p.test)}, "
              f"{db.scalar('SELECT COUNT(*) FROM log')} log lines, {db.scalar('SELECT COUNT(*) FROM runs')} runs in the database")
    except AssertionError as e:
        print(f"\nSELFTEST FAILED: {e}")
        sys.exit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
