"""STAGE 6  EVAL  (thesis 7.10, 7.12-7.14)
Full ranking of every target over ALL items (history excluded, no sampled negatives) for every final run, on VALIDATION and TEST. Stored per run and view:
the ranks (table `ranks`, aligned with the stored user indices; splits `test` / `val` = full catalog, `<split>@cold` = cold-only pool, `test@S|Q|C` = single-expert
ranks) and metrics per target subset (all, warm, warm_macro, five segments, sparse) in `metrics`: NDCG / Recall / Precision @k, MRR, MPR, CWP, sparse precision /
hits, plus ARP, coverage, Gini and exposure shares of the top-k lists (test only); the cold-only pool has its own split `<split>_coldpool`.
Views (suffix `_p`, `_c`, `_b` on the split names): the same baseline plus a prior / cold-offset / count-penalty item term (`models.Adjust`).
OPERATING POINT (7.10): every model with an additive item term (the proposed model: gamma x log prior; the views: w x) gets its strength chosen on VALIDATION ONLY:
the largest Sparse Recall@50 among the strengths whose overall NDCG@10 and warm-macro NDCG@10 stay within `stats.delta_rel` of the strongest plain baseline R
(one-sided lower bound of a paired bootstrap, `eval.gamma_bootstrap` resamples). No feasible strength = w 0 and `feasible` 0 in table `operating`, reported as a result.
The whole strength grid is stored in `frontier` (validation and test) for the frontier plots."""
import json, time
import numpy as np
from .compute import pick_device
from .constants import COLD, SPARSE_IDS
from .config import fingerprint
from .data import load_data
from .db import from_blob, to_blob
from .metrics import exposure_rows, hit_rows, macro_weights, metric_rows, per_user, pool_rows, rank_instances, segment_masks, set_rows
from .progress import bar, fmt_time
from .s4_models import Adjust
from .s5_train import has_refit, restore


def test_subset(data, cfg):
    n = len(data.p.test)
    k = cfg.eval.n_test_users
    return np.arange(n) if not k or k >= n else np.sort(np.random.default_rng(cfg.seed).choice(n, k, replace=False))


class Ev:
    """What every evaluation of one data set shares."""
    def __init__(self, cfg, db, data, dev):
        self.cfg, self.db, self.data, self.dev, p = cfg, db, data, dev, data.p
        self.pools = {"cold": p.counts[1:] == 0, "warm": p.counts[1:] > 0}
        self.n_cold, self.n_warm = int(self.pools["cold"].sum()), int(self.pools["warm"].sum())
        self.idx = {"test": test_subset(data, cfg), "val": np.arange(len(p.val))}
        self.inst = {"test": [p.test[i] for i in self.idx["test"]], "val": list(p.val)}
        self.tgt = {s: np.array([t for _, _, t in v]) for s, v in self.inst.items()}
        self.seg = {s: p.segment[t] for s, t in self.tgt.items()}
        self.wm = {s: macro_weights(g) for s, g in self.seg.items()}
        self.temps, self.t_idx = list(cfg.eval.temperatures), {}      # temperature of the log-likelihood: fitted on validation per (run, view), then used on test

    def loglik_rows(self, ll, split, key):
        """Target log-likelihood per segment at the temperature that maximises the mean validation log-likelihood of this model view."""
        if split == "val":
            self.t_idx[key] = int(np.argmax(ll.mean(0)))
        i = self.t_idx.get(key, self.temps.index(1.0) if 1.0 in self.temps else 0)
        x, seg = ll[:, i], self.seg[split]
        rows = [(name, "loglik", float(x[m].mean()), int(m.sum())) for name, m in segment_masks(seg).items() if m.any()] + [("all", "temperature", float(self.temps[i]), len(x))]
        return rows
    def evaluate(self, model, split, full, desc=None, key=None):
        """-> (rows, cold-pool rows, {rank-split suffix: ranks}). full: top-k lists, exposure, single-expert ranks (test of the model itself)."""
        cfg, p, ks = self.cfg, self.data.p, self.cfg.eval.ks
        res = rank_instances(model, self.inst[split], self.data, self.dev, cfg.eval.batch_users, desc=desc, topk=max(ks) if full else 0, pools=self.pools, experts=full, temps=self.temps)
        ranks, tops, pr, ex, ll = res if full else (res[0], None, res[1], {}, res[2])
        cold, cwp = pool_rows(pr["cold"], pr["warm"], self.seg[split], ks, self.n_cold, self.n_warm)
        rows = metric_rows(ranks, self.seg[split], ks, p.n_items) + cwp + self.loglik_rows(ll, split, key)
        if full:
            rows += exposure_rows(tops, p.counts, p.segment, p.n_items, ks) + hit_rows(tops, self.tgt[split], p.segment, ks)
            if split == "test" and p.test_sets:                      # future-window protocol: set targets (thesis 8.4)
                rows += set_rows(tops, [p.test_sets[i] for i in self.idx["test"]], [5, 10, 20])
        return rows, cold, {"": ranks, "@cold": pr["cold"], **{f"@{k}": x for k, x in ex.items()}}

    def store(self, rid, split, rows, cold, arrays):
        db = self.db
        with db.tx():
            db.run("DELETE FROM metrics WHERE run_id=? AND split IN (?, ?)", (rid, split, f"{split}_coldpool"))
            db.run("DELETE FROM ranks WHERE run_id=? AND (split=? OR split LIKE ?)", (rid, split, split + "@%"))
            base = split.split("_")[0]
            db.many("INSERT INTO ranks(run_id, split, idx, ranks) VALUES (?,?,?,?)",
                    [(rid, split + s, to_blob(self.idx[base].astype(np.int32)), to_blob(x.astype(np.float32))) for s, x in arrays.items()])
            db.many("INSERT INTO metrics(run_id, split, segment, metric, value, n) VALUES (?,?,?,?,?,?)",
                    [(rid, split, *x) for x in rows] + [(rid, f"{split}_coldpool", *x) for x in cold])

    def grid_rows(self, ranks_by_w, split):
        """Frontier rows (w, segment, metric, value): overall and warm-macro NDCG@10, Sparse and Cold Recall@50."""
        seg, wm, out = self.seg[split], self.wm[split], []
        for w, r in ranks_by_w.items():
            u = per_user(r, "ndcg@10")
            out += [(w, "all", "ndcg@10", float(u.mean())), (w, "warm_macro", "ndcg@10", float((u * wm).mean()))]
            for name, m in (("sparse", np.isin(seg, SPARSE_IDS)), ("cold", seg == COLD)):
                if m.any():
                    out.append((w, name, "recall@50", float((r[m] < 50).mean())))
        return out

    def operate(self, model, ref, accuracy=False):
        """The operating-point rule (7.10) on validation -> (w*, feasible, frontier rows, per-weight validation ranks).
        accuracy=True (accuracy track, AO6 / PP2): the strength that maximises overall validation NDCG@10, no constraint."""
        cfg = self.cfg
        ws, B, delta, alpha = cfg.eval.gammas, cfg.eval.gamma_bootstrap, cfg.stats.delta_rel, cfg.stats.alpha
        R = rank_instances(model, self.inst["val"], self.data, self.dev, cfg.eval.batch_users, ws=ws)
        rows, seg, wm = self.grid_rows(R, "val"), self.seg["val"], self.wm["val"]
        n, step = len(seg), max(1, int(2e7 // max(len(seg), 1)))

        def lower(a, b):  # lower bound of the relative difference of the means, same resamples for every weight
            g, rel = np.random.default_rng(cfg.seed), []
            for s in range(0, B, step):
                i = g.integers(0, n, (min(step, B - s), n))
                rel.append(a[i].mean(1) / b[i].mean(1) - 1)
            return float(np.percentile(np.concatenate(rel), 100 * alpha))

        sparse, best = np.isin(seg, SPARSE_IDS), None
        for w in ws:
            u = per_user(R[w], "ndcg@10")
            if accuracy:
                if best is None or float(u.mean()) > best[1]:
                    best = (w, float(u.mean()))
                continue
            ok = min(lower(u, ref), lower(u * wm, ref * wm)) >= -delta
            sp = float((R[w][sparse] < 50).mean()) if sparse.any() else 0.0
            if ok and (best is None or sp > best[1]):
                best = (w, sp)
        return (best[0] if best else 0.0), best is not None, rows, R


def item_terms(ev, log):
    """Item vectors of the views: p = standardised log prior of the `eval.prior_from` run, c = cold indicator, b = standardised -log(1 + n)."""
    import torch
    cfg, db, data = ev.cfg, ev.db, ev.data
    n = data.p.counts.astype(np.float64)
    z = lambda v: np.r_[0.0, (v[1:] - v[1:].mean()) / max(v[1:].std(), 1e-6)]
    xs = {"c": (n == 0).astype(np.float32), "b": z(-np.log1p(n)).astype(np.float32)}
    r = db.one("SELECT id FROM runs WHERE variant=? AND kind='final' AND status='done' AND data_id=? ORDER BY seed LIMIT 1", (cfg.eval.prior_from, data.id))
    if r:
        pm, _ = restore(db, r["id"], data, ev.dev)
        with torch.no_grad():
            xs["p"] = z(pm.b().cpu().numpy()).astype(np.float32)
    elif cfg.eval.adjust.get("p"):
        raise AssertionError(f"eval.adjust.p needs a finished final run of '{cfg.eval.prior_from}' (eval.prior_from) on this data set; train it first (python -m afhe train)")
    return {k: torch.from_numpy(v).to(ev.dev) for k, v in xs.items()}


def reference(ev, runs, log):
    """The strongest PLAIN baseline on validation (overall NDCG@10, mean over seeds) and its per-user validation NDCG@10 (mean over seeds)."""
    db, data = ev.db, ev.data
    best = {}
    for v in ev.cfg.stats.best_baseline_from:
        arr = [per_user(from_blob(x["ranks"]), "ndcg@10") for x in db.all(
            "SELECT k.ranks FROM ranks k JOIN runs r ON r.id=k.run_id WHERE r.variant=? AND r.kind='final' AND r.data_id=? AND k.split='val'", (v, data.id))]
        if arr:
            best[v] = np.mean(arr, 0)
    assert best, "no plain baseline has validation ranks"
    name = max(best, key=lambda v: best[v].mean())
    log.info(f"operating-point reference R = {name} (validation NDCG@10 {best[name].mean():.4f})")
    return name, best[name]


def run(cfg, db, log, force=False):
    t0, data, dev = time.time(), load_data(db, cfg), pick_device(cfg, log)
    ev, ks = Ev(cfg, db, data, dev), cfg.eval.ks
    runs = db.all("SELECT id, variant, seed FROM runs WHERE kind='final' AND status='done' AND data_id=? ORDER BY id", (data.id,))
    assert runs, "no final runs; run:  python -m afhe train"
    has = lambda rid, split: db.scalar("SELECT 1 FROM metrics WHERE run_id=? AND split=? LIMIT 1", (rid, split))
    # pass 1: validation ranks of the plain models: the strongest one is the reference R of the operating-point rule
    for r in runs:
        if force or not has(r["id"], "val"):
            model, _ = restore(db, r["id"], data, dev)
            if not hasattr(model, "decomp"):
                ev.store(r["id"], "val", *ev.evaluate(model, "val", False, f"{r['variant']} s{r['seed']} val", key=(r["id"], "")))
    rname, ref = reference(ev, runs, log)
    xs = item_terms(ev, log)
    pb, done = bar(total=len(runs), desc="eval", unit="run"), 0
    for r in runs:
        pb.update(1)
        model, _ = restore(db, r["id"], data, dev)
        refit = cfg.eval.refit and has_refit(db, r["id"])
        final_model = restore(db, r["id"], data, dev, refit=True)[0] if refit else model          # the model that meets the test targets (thesis 6.3)
        wrap = lambda base, v: base if not v else Adjust(base, xs[v]).to(dev)
        views = [(v, wrap(model, v), wrap(final_model, v)) for v in [""] + [v for v, names in cfg.eval.adjust.items() if r["variant"] in names and v in xs]]
        log.info(f"{r['variant']} s{r['seed']}: views {[v or 'model' for v, _, _ in views]}{' (test on the refit model)' if refit else ''}")
        for view, m, m_test in views:
            sfx = f"_{view}" if view else ""
            if not force and has(r["id"], "test" + sfx) and has(r["id"], "val" + sfx):
                continue
            e0, tag = time.time(), f"{r['variant']}{'+' + view.upper() if view else ''} s{r['seed']}"
            if hasattr(m, "decomp"):
                w, ok, vrows, _ = ev.operate(m, ref, r["variant"] in cfg.eval.accuracy_gamma)
                m.set_w(w)
                m_test.set_w(w)
                trows = ev.grid_rows(rank_instances(m_test, ev.inst["test"], data, dev, cfg.eval.batch_users, ws=cfg.eval.gammas), "test")
                with db.tx():
                    db.run("DELETE FROM frontier WHERE run_id=? AND view=?", (r["id"], view))
                    db.run("INSERT OR REPLACE INTO operating(run_id, view, gamma, feasible, ref, info) VALUES (?,?,?,?,?,?)",
                           (r["id"], view, w, int(ok), rname, json.dumps({"grid": list(cfg.eval.gammas)})))
                    db.many("INSERT INTO frontier(run_id, view, split, gamma, segment, metric, value) VALUES (?,?,?,?,?,?,?)",
                            [(r["id"], view, s, *x) for s, rows in (("val", vrows), ("test", trows)) for x in rows])
                ev.store(r["id"], "val" + sfx, *ev.evaluate(m, "val", False, key=(r["id"], view)))
                log.info(f"{tag}: operating point {w:g}{'' if ok else ' (no feasible strength)'}")
            elif not has(r["id"], "val" + sfx):
                ev.store(r["id"], "val" + sfx, *ev.evaluate(m, "val", False, key=(r["id"], view)))
            rows, cold, arrays = ev.evaluate(m_test, "test", view == "", desc=tag, key=(r["id"], view))
            ev.store(r["id"], "test" + sfx, rows, cold, arrays)
            v = {(s, k): x for s, k, x, _ in rows}
            done += 1
            log.info(f"{tag}: NDCG@10 all {v[('all', 'ndcg@10')]:.4f} sparse {v.get(('sparse', 'ndcg@10'), float('nan')):.4f} "
                     f"cold {v.get(('cold', 'ndcg@10'), float('nan')):.4f} | {fmt_time(time.time() - e0)}")
    pb.close()
    db.stage_finish("eval", fingerprint(cfg, "eval", extra=[data.id]), time.time() - t0, {"views_evaluated": done, "runs_total": len(runs), "test_users": len(ev.idx["test"]), "ks": list(ks), "reference": rname})
    log.info(f"evaluation finished: {done} views in {fmt_time(time.time() - t0)} ({len(ev.idx['test']):,} test users, {data.p.n_items:,} items)")
