"""STAGE 7  ANALYZE  (thesis 7.15, 7.18; the behaviour analyses are in s7_behaviour)
Gate analysis of the models in analysis.gate_models: mean / variance of the gate weights per segment and as a function of log(1+n_i), text
quality and user history length, normalised entropy (collapse check), cold-vs-head effect size, per-item mean weights (for P4). Plus efficiency:
parameters, training time per epoch, inference time per 1,000 user-item pairs and per user for full ranking, GPU memory."""
import time
import numpy as np
import torch
from .compute import pick_device
from .config import fingerprint
from .data import load_data
from .db import to_blob
from .metrics import pad_batch, rank_instances
from .progress import bar, fmt_time
from .constants import BRANCHES, SEGMENTS
from .s5_train import restore
from .s7_behaviour import run_all as behaviour


class GateAcc:
    """Accumulates per-item and per-user gate statistics over batches of users (numpy)."""
    def __init__(self, n_items, K):
        self.s, self.s2, self.h = np.zeros((n_items, K)), np.zeros((n_items, K)), np.zeros(n_items)
        self.users, self.u_mean, self.u_len = 0, [], []

    def add(self, g, lens):  # g [B, N, K]
        self.s += g.sum(0)
        self.s2 += (g ** 2).sum(0)
        self.h += (-(g * np.log(g + 1e-12)).sum(-1) / np.log(g.shape[2])).sum(0)  # normalised entropy: 1 = uniform, 0 = collapsed
        self.users += len(g)
        self.u_mean.append(g.mean(1))
        self.u_len.append(lens)

    def result(self):
        n = self.users
        return self.s / n, self.s2 / n, self.h / n, np.concatenate(self.u_mean), np.concatenate(self.u_len)


def _ent(mu):
    mu = np.clip(mu, 1e-12, 1)
    return float(-(mu * np.log(mu)).sum() / np.log(len(mu)))


def gate_rows(res, seg, counts, q, bins):
    """-> [(group, key, mean[K], var[K], entropy, n)]; seg / counts / q are per item (items 1..N)."""
    mean, m2, ent, umean, ulen = res
    rows = []

    def group(name, key, mask):
        if mask.any():
            mu = mean[mask].mean(0)
            rows.append((name, key, mu, np.maximum(m2[mask].mean(0) - mu ** 2, 0), float(ent[mask].mean()), int(mask.sum())))
    group("overall", "all", np.ones(len(mean), bool))
    for k, s in enumerate(SEGMENTS):
        group("segment", s, seg == k)
    lc = np.log1p(counts)
    edges = np.linspace(lc.min(), lc.max() + 1e-9, bins + 1)
    b = np.clip(np.digitize(lc, edges[1:-1]), 0, bins - 1)
    for i in range(bins):
        group("count_bin", f"log1p(n) {edges[i]:.1f}-{edges[i + 1]:.1f}", b == i)
    qb = np.digitize(q, np.quantile(q, [.25, .5, .75]))
    for i in range(4):
        group("quality_bin", f"text-length quartile {i + 1}", qb == i)
    ub = np.digitize(ulen, np.quantile(ulen, [.25, .5, .75]))
    for i in range(4):
        m = ub == i
        if m.any():
            mu = umean[m].mean(0)
            rows.append(("length_bin", f"history-length quartile {i + 1}", mu, umean[m].var(0), _ent(mu), int(m.sum())))
    seg_rows = {x[1]: x for x in rows if x[0] == "segment"}
    if "cold" in seg_rows and "head" in seg_rows:  # Cohen's d between the Cold and Head segments, per branch
        c, h = seg_rows["cold"], seg_rows["head"]
        d = (c[2] - h[2]) / np.sqrt(np.maximum((c[3] + h[3]) / 2, 1e-12))
        rows.append(("effect", "cold_vs_head (Cohen d)", d, np.full(len(d), np.nan), float("nan"), c[5] + h[5]))
    return rows


def _cols(vec, branches):
    return [float(vec[branches.index(b)]) if b in branches else None for b in BRANCHES]


def analyze_gate(db, cfg, data, log, dev, force):
    names, p = cfg.analysis.gate_models, data.p
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.analysis.gate_users, len(p.test))
    users = [p.test[i] for i in np.sort(rng.choice(len(p.test), k, replace=False))]
    seg, counts, q = p.segment[1:], p.counts[1:], np.log1p(data.ntok[1:])
    runs = db.all("SELECT id, variant, seed FROM runs WHERE kind='final' AND status='done' AND data_id=? AND variant IN (%s) ORDER BY id" % ",".join("?" * len(names)), (data.id, *names))
    n = 0
    for r in runs:
        if not force and db.scalar("SELECT 1 FROM gate WHERE run_id=? LIMIT 1", (r["id"],)):
            continue
        model, _ = restore(db, r["id"], data, dev)
        if len(getattr(model, "K", [])) < 2 or getattr(model.fuser if hasattr(model, "fuser") else model, "mode", None) in ("stack", "rrf", "poe"):
            continue                                                  # a single expert or a gate-free fusion has no gate weights to analyse
        acc, B = GateAcc(p.n_items, len(model.K)), cfg.eval.batch_users
        with torch.no_grad():
            for s in bar(range(0, len(users), B), desc=f"gate {r['variant']} s{r['seed']}", unit="batch", leave=False):
                u, hist = pad_batch(users[s:s + B], data.L, dev)
                _, parts = model(u, hist, None)
                g = parts["g"].expand(len(u), p.n_items, len(model.K))
                acc.add(g.double().cpu().numpy(), (hist > 0).sum(1).cpu().numpy())
        res = acc.result()
        rows = [(r["id"], grp, key, *_cols(mu, model.K), *_cols(var, model.K), ent, nn) for grp, key, mu, var, ent, nn in gate_rows(res, seg, counts, q, cfg.analysis.gate_bins)]
        with db.tx():
            db.run("DELETE FROM gate WHERE run_id=?", (r["id"],))
            db.many("INSERT INTO gate(run_id, grp, key, g_l, g_m, g_g, var_l, var_m, var_g, entropy, n) VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
            db.run("INSERT OR REPLACE INTO gate_items(run_id, branches, data) VALUES (?,?,?)", (r["id"], "".join(model.K), to_blob(res[0].astype(np.float32))))
        n += 1
    return n


@torch.no_grad()
def efficiency(db, cfg, data, log, dev, force):
    p, rows = data.p, db.all("SELECT variant, MIN(id) AS id FROM runs WHERE kind='final' AND status='done' AND data_id=? GROUP BY variant", (data.id,))
    sample, n = p.test[:min(64, len(p.test))], 0
    for r in rows:
        if not force and db.scalar("SELECT 1 FROM efficiency WHERE variant=?", (r["variant"],)):
            continue
        model, _ = restore(db, r["id"], data, dev)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        rank_instances(model, sample, data, dev, cfg.eval.batch_users)
        full_ms = 1000 * (time.perf_counter() - t) / len(sample)
        u, hist = pad_batch(sample[:32], data.L, dev)
        cand = torch.randint(1, p.n_items + 1, (len(u), 1000), device=dev)
        model(u, hist, cand)  # warm-up
        t = time.perf_counter()
        for _ in range(3):
            model(u, hist, cand)
        pairs_ms = 1000 * (time.perf_counter() - t) / 3 / len(u)          # ms to score 1,000 user-item pairs (one user's 1,000 candidates)
        db.run("INSERT OR REPLACE INTO efficiency VALUES (?,?,?,?,?,?,?,?)",
               (r["variant"], r["id"], db.scalar("SELECT n_params FROM runs WHERE id=?", (r["id"],)), db.scalar("SELECT AVG(seconds) FROM epochs WHERE run_id=?", (r["id"],)),
                pairs_ms, full_ms, torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else None, dev))
        db.commit()
        n += 1
    return n


def run(cfg, db, log, force=False):
    t0, data, dev = time.time(), load_data(db, cfg), pick_device(cfg, log)
    g = analyze_gate(db, cfg, data, log, dev, force)
    e = efficiency(db, cfg, data, log, dev, force)
    b = behaviour(db, cfg, data, log, dev, force)
    db.stage_finish("analyze", fingerprint(cfg, "analysis", extra=data.id), time.time() - t0, {"gate_runs": g, "efficiency_variants": db.scalar("SELECT COUNT(*) FROM efficiency"), "behaviour_runs": b})
    log.info(f"analysis finished: gate statistics for {g} runs, efficiency for {e} variants in {fmt_time(time.time() - t0)}")
