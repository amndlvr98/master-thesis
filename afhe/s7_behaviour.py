"""STAGE 7b  BEHAVIOUR ANALYSES  (thesis 7.18, run by `python -m afhe analyze`)
  routing      agreement of the gate weights with "which expert ranks the target best": per expert the AUC of g_k(target) for the event "k is the best available expert"
  knockout     faithfulness: Spearman correlation across users between the weight the gate gave an expert on the user's top-10 items and the NDCG@10 the target loses
               when that expert is removed (availability 0, gate renormalised)
  degradation  text embeddings shuffled / replaced by noise: how much of the Sparse and Cold quality is text
  shrinkage    the learned prior strength kappa (items per text-quality quartile) and the mean posterior weight lambda per segment"""
import numpy as np
import torch
from .constants import COLLABORATIVE, SEGMENTS
from .metrics import metric_rows, pad_batch, rank_instances
from .progress import bar
from .s5_train import restore


def auc(score, label):
    """Mann-Whitney AUC of `score` for the boolean `label` (ties averaged); nan when a class is empty."""
    pos = int(label.sum())
    if pos == 0 or pos == len(label):
        return float("nan")
    _, inv = np.unique(score, return_inverse=True)
    cnt = np.bincount(inv)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos)))


def _spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")


def _sample(data, cfg):
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.analysis.gate_users, len(data.p.test))
    return [data.p.test[i] for i in np.sort(rng.choice(len(data.p.test), k, replace=False))]


def _ndcg10(rank):
    return np.where(rank < 10, 1 / np.log2(rank + 2), 0.0)


@torch.no_grad()
def routing_and_knockout(db, cfg, data, log, dev, force):
    users, p, did = _sample(data, cfg), data.p, data.id
    names = cfg.analysis.gate_models
    runs = db.all("SELECT id, variant FROM runs WHERE kind='final' AND status='done' AND data_id=? AND variant IN (%s) ORDER BY id" % ",".join("?" * len(names)), (did, *names))
    done = 0
    for r in runs:
        if not force and db.scalar("SELECT 1 FROM routing WHERE run_id=? LIMIT 1", (r["id"],)):
            continue
        model, _ = restore(db, r["id"], data, dev)
        if not hasattr(model, "fuser") or len(model.K) < 2 or model.fuser.mode in ("stack", "rrf", "poe", "user"):
            continue
        K, B = len(model.K), cfg.eval.batch_users
        gt, best, drops, weights = [], [], [[] for _ in range(K)], [[] for _ in range(K)]
        for s in bar(range(0, len(users), B), desc=f"behaviour {r['variant']}", unit="batch", leave=False):
            chunk = users[s:s + B]
            u, hist = pad_batch(chunk, data.L, dev)
            tgt = torch.tensor([t for _, _, t in chunk], device=dev)
            seen = torch.zeros(len(chunk), p.n_items + 1, dtype=torch.bool, device=dev).scatter_(1, hist, True)[:, 1:]
            score, parts = model(u, hist, None)
            g = parts["g"].expand(len(chunk), p.n_items, K)
            rows = torch.arange(len(chunk), device=dev)
            gt.append(g[rows, tgt - 1].cpu().numpy())
            ranks = []
            for j, sk in enumerate(parts["S"]):
                sk = sk.masked_fill(seen, float("-inf"))
                rank = (sk > sk.gather(1, (tgt - 1)[:, None])).sum(1).float()
                if model.K[j] == COLLABORATIVE:
                    rank = torch.where(parts["cnt"][tgt] > 0, rank, torch.full_like(rank, float("inf")))   # no evidence for a cold target
                ranks.append(rank)
            best.append(torch.stack(ranks, 1).argmin(1).cpu().numpy())
            full = score.masked_fill(seen, float("-inf"))
            top = full.topk(10, dim=1).indices
            full_rank = (full > full.gather(1, (tgt - 1)[:, None])).sum(1).cpu().numpy()
            for j in range(K):
                ko = model.knockout(u, hist, j).masked_fill(seen, float("-inf"))
                ko_rank = (ko > ko.gather(1, (tgt - 1)[:, None])).sum(1).cpu().numpy()
                drops[j].append(_ndcg10(full_rank) - _ndcg10(ko_rank))
                weights[j].append(g[rows[:, None], top, j].mean(1).cpu().numpy())
        gt, best = np.concatenate(gt), np.concatenate(best)
        out_r = [(did, r["id"], r["variant"], model.K[j], auc(gt[:, j], best == j), len(best)) for j in range(K)]
        out_k = [(did, r["id"], r["variant"], model.K[j], _spearman(np.concatenate(weights[j]), np.concatenate(drops[j])), float(np.concatenate(drops[j]).mean()), len(best)) for j in range(K)]
        with db.tx():
            db.run("DELETE FROM routing WHERE run_id=?", (r["id"],))
            db.run("DELETE FROM knockout WHERE run_id=?", (r["id"],))
            db.many("INSERT INTO routing(data_id, run_id, model, expert, auc, n) VALUES (?,?,?,?,?,?)", out_r)
            db.many("INSERT INTO knockout(data_id, run_id, model, expert, spearman, mean_drop, n) VALUES (?,?,?,?,?,?,?)", out_k)
        done += 1
    return done


@torch.no_grad()
def degradation(db, cfg, data, log, dev, force):
    """Quality with the text embeddings shuffled across items / replaced by noise of the same scale (the buffers named T, Tw, Twn of the model)."""
    users, seg, done = _sample(data, cfg), data.p.segment[[t for _, _, t in _sample(data, cfg)]], 0
    for v in cfg.analysis.degrade_models:
        r = db.one("SELECT id FROM runs WHERE variant=? AND kind='final' AND status='done' AND data_id=? ORDER BY seed LIMIT 1", (v, data.id))
        if r is None or (not force and db.scalar("SELECT 1 FROM degradation WHERE run_id=? LIMIT 1", (r["id"],))):
            continue
        model, _ = restore(db, r["id"], data, dev)
        text = [(n, b) for n, b in model.named_buffers() if n.split(".")[-1] in ("T", "Tw", "Twn")]
        original = [b.clone() for _, b in text]
        gen = torch.Generator().manual_seed(cfg.seed)
        perm = torch.cat([torch.zeros(1, dtype=torch.long), torch.randperm(data.p.n_items, generator=gen) + 1])
        rows = []
        for mode in ("none", "shuffle", "noise"):
            for (_, b), o in zip(text, original):
                b.copy_(o if mode == "none" else o[perm.to(o.device)] if mode == "shuffle" else torch.randn_like(o) * o[1:].std())
            res = metric_rows(rank_instances(model, users, data, dev, cfg.eval.batch_users), seg, [10, 50], data.p.n_items)
            rows += [(data.id, r["id"], v, mode, s, m, x) for s, m, x, _ in res if (m in ("ndcg@10", "recall@50")) and s in ("all", "warm_macro", "sparse", "cold")]
        for (_, b), o in zip(text, original):
            b.copy_(o)
        with db.tx():
            db.run("DELETE FROM degradation WHERE run_id=?", (r["id"],))
            db.many("INSERT INTO degradation(data_id, run_id, model, mode, segment, metric, value) VALUES (?,?,?,?,?,?,?)", rows)
        done += 1
    return done


@torch.no_grad()
def shrinkage(db, cfg, data, log, dev, force):
    """kappa_i = softplus(a + b q_i) and lambda_i = n_i / (n_i + kappa_i) of the learned shrinkage representation: mean kappa per text-length quartile, mean lambda per segment."""
    done = 0
    for r in db.all("SELECT id FROM runs WHERE variant='afhe' AND kind='final' AND status='done' AND data_id=?", (data.id,)):
        if not force and db.scalar("SELECT 1 FROM shrinkage WHERE run_id=? LIMIT 1", (r["id"],)):
            continue
        model, _ = restore(db, r["id"], data, dev)
        net = getattr(model, "net", None)
        if net is None or getattr(net, "repr", None) != "shrinkage":
            continue
        kappa = torch.nn.functional.softplus(net.kap[0] + (net.kap[1] * net.q if net.kappa_text else 0.0))[1:].cpu().numpy()
        n, q = data.p.counts[1:].astype(float), net.q[1:].cpu().numpy()
        lam, seg = n / (n + kappa), data.p.segment[1:]
        edges = np.quantile(q, [0.25, 0.5, 0.75])
        rows = [(data.id, r["id"], "kappa", "all items", float(kappa.mean()))]
        rows += [(data.id, r["id"], "kappa", f"text-length quartile {i + 1}", float(kappa[np.digitize(q, edges) == i].mean())) for i in range(4) if (np.digitize(q, edges) == i).any()]
        rows += [(data.id, r["id"], "lambda", s, float(lam[seg == i].mean())) for i, s in enumerate(SEGMENTS) if (seg == i).any()]
        with db.tx():
            db.run("DELETE FROM shrinkage WHERE run_id=?", (r["id"],))
            db.many("INSERT INTO shrinkage(data_id, run_id, grp, key, value) VALUES (?,?,?,?,?)", rows)
        done += 1
    return done


def run_all(db, cfg, data, log, dev, force):
    n = routing_and_knockout(db, cfg, data, log, dev, force), degradation(db, cfg, data, log, dev, force), shrinkage(db, cfg, data, log, dev, force)
    log.info(f"behaviour analyses: routing/knock-out {n[0]} runs, text degradation {n[1]} models, shrinkage {n[2]} runs")
    return sum(n)
