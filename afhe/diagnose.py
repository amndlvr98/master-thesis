"""DIAGNOSTIC PHASE  D0-D8  (thesis 9.2)   python -m afhe diagnose     (after train + eval; reads the database, changes no run)
The preliminary study showed that implementation and protocol faults can mimic scientific negatives. Every check writes (check, item, value, status, detail) rows to
table `diagnostics`; the report shows them and the checklist requires D0-D3 to pass before any new claim.
  D0 baselines reproduce published NDCG@10 (within 15%) on data set R   D1 learned models >= popularity on validation   D2 graph leakage: supervised positives scored
  with their edge visible vs removed; graph expert alone vs popularity   D3 full CE vs sampled vs sampled + logQ   D4 cold chance check of the training-free kNN
  D5 noise floor (seed SD per metric and segment, margin delta)   D6 configuration audit   D7 power for the non-inferiority test   D8 graph expert with and without."""
import json
import time
import numpy as np
import torch
from .compute import pick_device
from .constants import COLLABORATIVE
from .data import load_data
from .metrics import rank_instances, summarize
from .s5_train import restore
from .s8_stats.evidence import Evidence
from .s8_stats.inference import align, superiority

NDCG10 = ("all", "ndcg@10")


class _Expert(torch.nn.Module):
    """One expert of a trained model as a stand-alone scorer (D2: the graph expert alone)."""
    def __init__(self, model, k):
        super().__init__()
        self.net = model.net if hasattr(model, "net") else model
        self.k = list(self.net.K).index(k)

    def forward(self, users, hist, cand=None, step=None):
        return self.net(users, hist, None)[1]["S"][self.k], None


def _chance_ndcg(n_pool, k=10):
    return float(sum(1 / np.log2(r + 2) for r in range(min(k, n_pool))) / n_pool)


class Diagnostics:
    def __init__(self, cfg, db, data, dev, log):
        self.cfg, self.db, self.data, self.dev, self.log, self.rows = cfg, db, data, dev, log, []

    def add(self, step, item, value, status, detail=""):
        self.rows.append((step, item, None if value is None else float(value), status, detail))

    def metric(self, variant, split, segment, metric):
        return self.db.scalar("SELECT AVG(m.value) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.kind='final' AND r.status='done' AND r.data_id=? "
                              "AND m.split=? AND m.segment=? AND m.metric=?", (variant, self.data.id, split, segment, metric))

    def per_run(self, variant, split, segment, metric):
        return [r[0] for r in self.db.all("SELECT m.value FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.variant=? AND r.kind='final' AND r.data_id=? AND m.split=? "
                                          "AND m.segment=? AND m.metric=?", (variant, self.data.id, split, segment, metric))]

    # ------------------------------------------------------------ D0, D1
    def d0(self):
        published = self.cfg.diagnostics.published or {}
        for model, refs in published.items():
            got = self.metric(model, "test", *NDCG10)
            if got is None:
                self.add("D0", model, None, "not evaluated", "no final run on this data set")
                continue
            ok = all(abs(got - r) / r <= 0.15 for r in refs)
            self.add("D0", model, got, "pass" if ok else "FAIL", f"published {refs}: within 15% of every value required")
        if not published:
            self.add("D0", "-", None, "not evaluated", "set diagnostics.published.<model> (NDCG@10 of >= 2 papers) and run on data set R (profile dataset_r)")

    def d1(self):
        pop = self.metric("popularity", "val", *NDCG10)
        if pop is None:
            return self.add("D1", "popularity", None, "not evaluated", "no popularity run")
        for v in self.cfg.diagnostics.learned:
            got = self.metric(v, "val", *NDCG10)
            if got is not None:
                self.add("D1", v, got, "pass" if got >= pop else "FAIL", f"popularity {pop:.4f}")

    # ------------------------------------------------------------ D2
    @torch.no_grad()
    def d2(self):
        pop_val = self.metric("popularity", "val", "warm", f"ndcg@{self.cfg.train.select_k}")
        for v in self.cfg.diagnostics.graph_models:
            rid = self.db.scalar("SELECT id FROM runs WHERE variant=? AND kind='final' AND status='done' AND data_id=? ORDER BY seed LIMIT 1", (v, self.data.id))
            if rid is None:
                self.add("D2", v, None, "not evaluated", "no final run")
                continue
            model, _ = restore(self.db, rid, self.data, self.dev)
            net = model.net if hasattr(model, "net") else model
            if getattr(net, "graph", None) is None or not hasattr(net, "_repr"):
                continue
            g, rng, E = net.graph, np.random.default_rng(self.cfg.seed), len(net.graph.eu)
            e = net._repr(net.P(net.T), net.counts, None)[0]
            held = torch.from_numpy(rng.random(E) < 0.25).to(self.dev)                          # a supervision set the size of the training split
            pick = torch.nonzero(held)[:, 0][torch.from_numpy(rng.permutation(int(held.sum()))[:2000]).to(self.dev)]
            mrr = {}
            for name, keep in (("edge visible", None), ("edge removed", ~held)):
                gu, gi = g._propagate(0.0, e, keep)
                score = gu[g.eu[pick]] @ gi.T / np.sqrt(net.d)
                score[:, 0] = float("-inf")
                rank = (score > score.gather(1, g.ei[pick][:, None])).sum(1).float()
                mrr[name] = float((1 / (rank + 1)).mean())
            gap = mrr["edge visible"] / max(mrr["edge removed"], 1e-9)
            self.add("D2", f"{v}: MRR of supervised positives, edge visible / removed", gap, "info", f"visible {mrr['edge visible']:.4f}, removed {mrr['edge removed']:.4f} (ratio near 1 = no leak)")
            if COLLABORATIVE in net.K:
                k = self.cfg.train.select_k
                v_ndcg = summarize(rank_instances(_Expert(model, COLLABORATIVE), self.data.p.val, self.data, self.dev, self.cfg.eval.batch_users), [k])[f"ndcg@{k}"]
                self.add("D2", f"{v}: graph expert alone, validation NDCG@{k}", v_ndcg, "pass" if pop_val is None or v_ndcg >= pop_val else "FAIL", f"popularity (warm) {pop_val}")

    # ------------------------------------------------------------ D3, D4
    def d3(self):
        pop = self.metric("popularity", "test", "head", "ndcg@10")
        for v in ("sasrec", "l1_sasrec_sampled", "l1_sasrec_logq"):
            head, cov = self.metric(v, "test", "head", "ndcg@10"), self.metric(v, "test", "all", "coverage@10")
            if head is None or pop is None:
                self.add("D3", v, None, "not evaluated", "no final run")
                continue
            n_items = cov * self.data.p.n_items if cov is not None else float("nan")
            ok = head >= 0.25 * pop and (cov is None or n_items >= 50)
            self.add("D3", f"{v}: Head NDCG@10 / popularity", head / pop, "pass" if ok else "FAIL", f"{n_items:.0f} distinct items in the top 10; criterion: >= 25% of popularity and >= 50 items")

    def d4(self):
        n_cold = int((self.data.p.counts[1:] == 0).sum())
        chance = _chance_ndcg(n_cold) if n_cold else float("nan")
        for v in ("knn", "content_only"):
            got = self.metric(v, "test_coldpool", "cold", "ndcg@10")
            if got is None:
                self.add("D4", v, None, "not evaluated", "no final run")
            else:
                self.add("D4", f"{v}: cold-pool NDCG@10 / chance", got / chance, "pass" if got >= 3 * chance else ("FAIL" if v == "knn" else "info"),
                         f"chance {chance:.5f} over {n_cold} cold items; the kNN must reach 3x chance")

    # ------------------------------------------------------------ D5, D6
    def d5(self):
        worst = 0.0
        for v in self.cfg.diagnostics.noise_models:
            for split, seg, metric in (("test", "all", "ndcg@10"), ("test", "head", "ndcg@10"), ("test", "sparse", "recall@50"), ("test_coldpool", "cold", "recall@20")):
                xs = self.per_run(v, split, seg, metric)
                if len(xs) > 1 and np.mean(xs) > 0:
                    cv = 100 * float(np.std(xs, ddof=1) / np.mean(xs))
                    worst = max(worst, cv) if (seg, metric) == NDCG10 else worst
                    self.add("D5", f"{v}: {seg} {metric}", cv, "info", f"mean {np.mean(xs):.4f} sd {np.std(xs, ddof=1):.4f} over {len(xs)} seeds (CV in %)")
        if worst:
            self.add("D5", "recommended margin delta (twice the largest overall-NDCG CV)", 2 * worst / 100, "pass" if 2 * worst / 100 <= self.cfg.stats.delta_rel else "FAIL",
                     f"stats.delta_rel = {self.cfg.stats.delta_rel}")

    def d6(self):
        for v, c in self.db.all("SELECT r.variant, c.json FROM runs r JOIN config c ON c.id = r.config_id WHERE r.kind='final' AND r.data_id=? GROUP BY r.variant", (self.data.id,)):
            t, f = json.loads(c)["train"], json.loads(c).get("fuse", {})
            self.add("D6", v, None, "info", f"loss={t['loss']} logq={t.get('logq')} n_neg={t['n_neg']} mix={t.get('neg_uniform_mix')} p_cold={t['p_cold']} p_hist={t['p_hist']} "
                     f"scheme={t.get('scheme')} refit={t.get('refit')} crossfit={f.get('crossfit')} select=NDCG@{t.get('select_k')}")

    # ------------------------------------------------------------ D7, D8
    def d7(self, ev):
        a, b = self.cfg.diagnostics.power_pair
        if not ev.has(a, b):
            return self.add("D7", f"{a} vs {b}", None, "not evaluated", "needs evaluated runs of both")
        x, y = align(ev.metric(a, "ndcg@10"), ev.metric(b, "ndcg@10"))
        d, delta = (x - y).mean(0), self.cfg.stats.delta_rel
        need = ((1.645 + 0.842) * float(d.std(ddof=1)) / (delta * float(y.mean()))) ** 2
        have = len(d)
        self.add("D7", f"users needed for non-inferiority at delta {delta:.0%} (80% power)", need, "pass" if have >= need else "FAIL", f"{have:,} test users; paired SD of NDCG@10 differences {d.std(ddof=1):.4f} ({a} vs {b})")

    def d8(self, ev):
        alpha, B, rng = self.cfg.stats.alpha, min(self.cfg.stats.bootstrap, 2000), np.random.default_rng(self.cfg.seed)
        for with_graph, without in self.cfg.diagnostics.graph_pairs:
            if not ev.has(with_graph, without):
                self.add("D8", f"{with_graph} vs {without}", None, "not evaluated", "needs evaluated runs of both")
                continue
            for metric, seg in (("ndcg@10", "all"), ("recall@50", "sparse")):
                a, b = align(ev.metric(with_graph, metric), ev.metric(without, metric))
                m = ev.masks[seg]
                r = superiority(a[:, m], b[:, m], None if seg == "all" else ev.target[m], B, rng, alpha)
                verdict = "graph helps" if r["ci_lo"] > 0 else "graph hurts" if r["ci_hi"] < 0 else "neutral"
                self.add("D8", f"{with_graph} - {without}: {seg} {metric}", r["estimate"], verdict, f"95% interval [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
            curve = [self.db.all("SELECT AVG(e.loss) l, AVG(e.val_warm) v FROM epochs e JOIN runs r ON r.id = e.run_id WHERE r.variant=? AND r.kind='final' AND r.data_id=? "
                                 "GROUP BY e.epoch ORDER BY e.epoch", (v, self.data.id)) for v in (with_graph, without)]
            self.add("D8", f"{with_graph} vs {without}: training loss at the last epoch / best validation NDCG", None, "info",
                     "; ".join(f"{v}: loss {c[-1]['l']:.3f}, best val {max(x['v'] for x in c):.4f}" for v, c in zip((with_graph, without), curve) if c))


def run(cfg, db, log, force=False):
    t0, data, dev = time.time(), load_data(db, cfg), pick_device(cfg, log)
    dg = Diagnostics(cfg, db, data, dev, log)
    steps = [dg.d0, dg.d1, dg.d2, dg.d3, dg.d4, dg.d5, dg.d6]
    for step in steps:
        step()
    try:
        ev = Evidence(cfg, db, data)
        dg.d7(ev)
        dg.d8(ev)
    except AssertionError as e:
        log.warn(f"D7 / D8 skipped: {e}")
    with db.tx():
        db.run("DELETE FROM diagnostics WHERE data_id=?", (data.id,))
        db.many("INSERT INTO diagnostics(step, item, value, status, detail, data_id) VALUES (?,?,?,?,?,?)", [(*r, data.id) for r in dg.rows])
    failed = sorted({r[0] for r in dg.rows if r[3] == "FAIL"})
    for step, item, value, status, detail in dg.rows:
        if status in ("pass", "FAIL"):
            log.info(f"{step} {status}: {item}" + (f" = {value:.4f}" if value is not None else "") + (f" ({detail})" if detail else ""))
    gate = [s for s in ("D0", "D1", "D2", "D3") if s in failed]
    log.info(f"diagnostic phase: {len(dg.rows)} rows in {time.time() - t0:.0f}s; " + (f"FAILED: {', '.join(failed)}" + (f" - the new architecture is built only when D0-D3 pass ({', '.join(gate)} did not)" if gate else "") if failed else "no failed check"))
