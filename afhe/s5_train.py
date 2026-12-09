"""STAGE 5  TRAIN + TUNE  (thesis 7.9, appendix B)
Training: one instance per (user, history prefix, next item); loss = cross-entropy of the fused score over [positive + negatives]
plus, for AFHE, auxiliary branch losses (lambda_aux) and a gate-entropy term (lambda_entropy). AFHE and the fusion baselines use
simulated cold start (items masked with probability p_cold, history IDs with p_hist) and LightGCN edge dropout.
Tuning: the same random-search budget on validation for every model (objective = warm + cold validation NDCG@10); the best
hyper-parameters are stored per model. Final runs: every variant x seed with its tuned hyper-parameters. Runs and weights live in the DB."""
import io, json, time, types
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C
from .compute import pick_device
from .config import fingerprint
from .db import STAGE_ORDER
from .metrics import rank_instances, summarize
from .progress import bar, fmt_time
from .s4_models import build_model

HP_SECTION = {"lr": "train", "weight_decay": "train", "p_cold": "train", "edge_dropout": "train", "lambda_aux": "train",
              "lambda_entropy": "train", "loss": "train", "dropout": "model", "d_f": "model", "weight_floor": "model"}
APPLIES = {"seq": {"lr", "weight_decay", "dropout", "d_f", "loss"}, "lightgcn": {"lr", "weight_decay", "d_f", "edge_dropout", "loss"},
           "concat": {"lr", "weight_decay", "dropout", "d_f", "edge_dropout", "p_cold"}, "afhe": set(HP_SECTION) - {"loss"},
           "acc": {"lr", "weight_decay", "dropout", "d_f", "edge_dropout", "lambda_aux", "weight_floor", "loss"}, "popularity": set()}
COLD_AWARE = ("afhe", "concat")  # families designed for cold start: tuned on warm + cold validation; all others on warm validation only


# ---------------------------------------------------------------- hyper-parameters
def with_hp(cfg, hp):
    """cfg with tuned hyper-parameters applied; options pinned by the variant or by --set always win."""
    c = C.clone(cfg)
    for k, v in hp.items():
        if f"{HP_SECTION[k]}.{k}" not in c.pinned:
            c[HP_SECTION[k]][k] = v
    return c


def sample_hps(cfg, n):
    """Trial 0 = config defaults, then n-1 random draws from tune.space restricted to the keys that apply to the model family."""
    keys, rng, trials = [k for k in cfg.tune.space if k in APPLIES[cfg.family]], np.random.default_rng(cfg.seed), [{}]
    while len(trials) < n and keys:
        hp = {k: cfg.tune.space[k][int(rng.integers(len(cfg.tune.space[k])))] for k in keys}
        if hp not in trials:
            trials.append(hp)
        elif len(trials) >= np.prod([len(cfg.tune.space[k]) for k in keys]):
            break
    return trials


def run_key(cfg, hp, seed, kind, data_id):
    return fingerprint(cfg, "data", "protocol", "embed", "model", "train", extra=[cfg.family, cfg.variant, hp, seed, kind, data_id])


# ---------------------------------------------------------------- batches
class Instances:
    """Training instances; histories are left-padded with 0."""
    def __init__(self, p, L):
        u, y, h = [], [], []
        for user, tr in p.train:
            for t in range(1, len(tr)):
                u.append(user), y.append(tr[t]), h.append(tr[max(0, t - L):t])
        assert u, "no training instances"
        self.u, self.y, self.h = np.array(u, np.int64), np.array(y, np.int64), np.zeros((len(u), L), np.int64)
        for i, x in enumerate(h):
            self.h[i, L - len(x):] = x

    def __len__(self):
        return len(self.u)

    def batch(self, idx, dev):
        return tuple(torch.from_numpy(a[idx]).to(dev) for a in (self.u, self.h, self.y))


class Negatives:
    """Mixture of uniform and popularity-stratified negatives (a segment is drawn uniformly, then an item inside it); training items only."""
    def __init__(self, p, mix, seed):
        warm = p.counts > 0
        self.uni, self.mix, self.rng = np.where(warm)[0], mix, np.random.default_rng(seed)
        self.pools = [x for x in (np.where((p.segment == k) & warm)[0] for k in range(4)) if len(x)]

    def sample(self, pos, n):
        B, r = len(pos), self.rng
        uni = self.uni[r.integers(0, len(self.uni), (B, n))]
        seg, strat = r.integers(0, len(self.pools), (B, n)), np.empty((B, n), np.int64)
        for k, pool in enumerate(self.pools):
            m = seg == k
            strat[m] = pool[r.integers(0, len(pool), int(m.sum()))]
        neg = np.where(r.random((B, n)) < self.mix, uni, strat)
        bad = neg == pos[:, None]
        neg[bad] = self.uni[r.integers(0, len(self.uni), int(bad.sum()))]
        return neg


# ---------------------------------------------------------------- training
def _loss(score, parts, cfg, target, mask):
    """Cross-entropy of the fused score (+ auxiliary branch losses, gate entropy). mask hides items that are not training items (full softmax)."""
    t = cfg.train
    ce = lambda x: F.cross_entropy(x if mask is None else x.masked_fill(mask, float("-inf")), target)
    loss = ce(score)
    if cfg.family in ("afhe", "acc") and parts is not None and parts["g"] is not None:
        if t.lambda_aux > 0:
            loss = loss + t.lambda_aux * sum(ce(s) for s in parts["S"])
        if t.lambda_entropy > 0:  # keeps the gate from collapsing onto one branch
            g = parts["g"]
            loss = loss + t.lambda_entropy * (g * torch.log(g + 1e-9)).sum(-1).mean()
    return loss


def _val(model, data, cfg, dev):
    """Warm / cold validation NDCG@10 by full ranking (cold = target without training interactions)."""
    v = data.p.val
    r, cold = rank_instances(model, v, data, dev, cfg.eval.batch_users), data.p.segment[[t for _, _, t in v]] == 4
    f = lambda x: summarize(x, [10])["ndcg@10"] if len(x) else 0.0
    return {"warm": f(r[~cold]), "cold": f(r[cold])}


def _params(model):
    names = {n for n, _ in model.named_parameters()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def fit(cfg, data, dev, seed, log=None, desc=""):
    """Train one model; the best epoch (warm-validation NDCG@10, early stopping) is restored. Returns (model, info)."""
    torch.manual_seed(seed)
    t, rng, t0 = cfg.train, np.random.default_rng(seed), time.time()
    model = build_model(cfg, data).to(dev)
    params = [q for q in model.parameters() if q.requires_grad]
    info = {"n_params": int(sum(q.numel() for q in params)), "history": [], "best_epoch": 0}
    if not params:  # popularity
        v = _val(model, data, cfg, dev)
        return model, {**info, "val_warm": v["warm"], "val_cold": v["cold"], "seconds": time.time() - t0}
    opt = torch.optim.Adam(params, lr=t.lr, weight_decay=t.weight_decay)
    inst, neg, N, sim = Instances(data.p, data.L), Negatives(data.p, t.neg_uniform_mix, seed), data.p.n_items, cfg.family in COLD_AWARE
    best, bad, full = {"warm": -1.0, "cold": 0.0, "state": None}, 0, t.loss == "full"
    not_train = torch.from_numpy(data.p.counts[1:] == 0).to(dev)[None, :]   # full softmax runs over TRAINING items only (no held-out item identity leaks)
    for ep in range(1, t.epochs + 1):
        e0, order, tot, nb = time.time(), rng.permutation(len(inst)), 0.0, 0
        model.train()
        opt.zero_grad()
        pb = bar(total=-(-len(order) // t.batch_size), desc=f"{desc} epoch {ep}/{t.epochs}", unit="batch", leave=False)
        for si, s in enumerate(range(0, len(order), t.batch_size)):
            idx = order[s:s + t.batch_size]
            users, hist, pos = inst.batch(idx, dev)
            cold = None
            if sim and t.p_cold > 0:
                cold = (torch.rand(N + 1, device=dev) < t.p_cold).float()
                cold[0] = 0
            step = types.SimpleNamespace(cold=cold, p_hist=t.p_hist if sim else 0.0, edge_dropout=t.edge_dropout)
            if full:
                score, parts = model(users, hist, None, step)                       # [B, N] over all items
                loss = _loss(score, parts, cfg, pos - 1, not_train)
            else:
                cand = torch.cat([pos[:, None], torch.from_numpy(neg.sample(inst.y[idx], t.n_neg)).to(dev)], 1)
                score, parts = model(users, hist, cand, step)
                loss = _loss(score, parts, cfg, torch.zeros(len(idx), dtype=torch.long, device=dev), None)
            (loss / cfg.compute.accum_steps).backward()
            if (si + 1) % cfg.compute.accum_steps == 0 or s + t.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(params, t.clip)
                opt.step()
                opt.zero_grad()
            tot, nb = tot + float(loss.item()), nb + 1
            pb.update(1)
        pb.close()
        v = _val(model, data, cfg, dev)
        info["history"].append({"epoch": ep, "loss": tot / nb, "warm": v["warm"], "cold": v["cold"], "sec": time.time() - e0})
        if log:
            spent = time.time() - t0
            log.info(f"epoch {ep:2d}/{t.epochs} loss {tot / nb:.4f} | val NDCG@10 warm {v['warm']:.4f} cold {v['cold']:.4f} | {time.time() - e0:.0f}s, "
                     f"elapsed {fmt_time(spent)}, at most {fmt_time(spent / ep * (t.epochs - ep))} left")
        if v["warm"] > best["warm"]:
            best, bad, info["best_epoch"] = {**v, "state": _params(model)}, 0, ep
        else:
            bad += 1
            if bad >= t.patience:
                break
    model.load_state_dict(best["state"], strict=False)
    return model, {**info, "val_warm": best["warm"], "val_cold": best["cold"], "seconds": time.time() - t0}


# ---------------------------------------------------------------- storage
def pack(model):
    buf = io.BytesIO()
    torch.save(_params(model), buf)
    return buf.getvalue()


def record_run(db, cfg, kind, seed, trial, hp, key, data_id, info, blob=None):
    cid = db.save_config(cfg)
    with db.tx():
        rid = db.run("INSERT INTO runs(name, variant, family, kind, seed, trial, config_id, hp, key, data_id, status, finished, seconds, best_epoch,"
                     " val_warm, val_cold, n_params) VALUES (?,?,?,?,?,?,?,?,?,?,'done',?,?,?,?,?,?)",
                     (f"{cfg.variant or cfg.family}_s{seed}" if kind == "final" else f"{cfg.variant}_t{trial}", cfg.variant, cfg.family, kind, seed, trial,
                      cid, json.dumps(hp), key, data_id, time.strftime("%Y-%m-%d %H:%M:%S"), round(info["seconds"], 1), info["best_epoch"],
                      info["val_warm"], info["val_cold"], info["n_params"])).lastrowid
        db.many("INSERT INTO epochs(run_id, epoch, loss, val_warm, val_cold, seconds) VALUES (?,?,?,?,?,?)",
                [(rid, h["epoch"], h["loss"], h["warm"], h["cold"], h["sec"]) for h in info["history"]])
        if blob is not None:
            db.run("INSERT INTO models(run_id, bytes, data) VALUES (?,?,?)", (rid, len(blob), blob))
    return rid


def restore(db, run_id, data, dev="cpu"):
    """Rebuild a trained model from the database (config snapshot + stored weights) -> (model in eval mode, cfg)."""
    cfg = C.from_json(db.scalar("SELECT c.json FROM runs r JOIN config c ON c.id = r.config_id WHERE r.id=?", (run_id,)))
    model, blob = build_model(cfg, data).to(dev), db.scalar("SELECT data FROM models WHERE run_id=?", (run_id,))
    if blob is not None:
        sd = torch.load(io.BytesIO(blob), map_location=dev)
        missing = {n for n, _ in model.named_parameters()} - set(sd)
        assert not missing, f"stored weights incomplete: {sorted(missing)[:3]}"
        model.load_state_dict(sd, strict=False)
    return model.eval(), cfg


# ---------------------------------------------------------------- stage entry points
def tune(cfg, cfg_of, db, log, data, names):
    dev, results = pick_device(cfg, log), {}
    for v in names:
        vc = cfg_of(v)
        if vc.family == "popularity":
            continue
        trials, scores = sample_hps(vc, cfg.tune.trials), []
        for i, hp in enumerate(trials):
            c = with_hp(vc, hp)
            key = run_key(c, hp, cfg.seed, "tune", data.id)
            row = db.one("SELECT val_warm, val_cold FROM runs WHERE key=? AND status='done'", (key,))
            if row is None:
                _, info = fit(c, data, dev, cfg.seed)
                record_run(db, c, "tune", cfg.seed, i, hp, key, data.id, info)
                row = {"val_warm": info["val_warm"], "val_cold": info["val_cold"]}
            scores.append((row["val_warm"] + row["val_cold"], hp, row))
            log.info(f"{v} trial {i + 1}/{len(trials)} {hp or 'defaults'} -> val NDCG@10 warm {row['val_warm']:.4f} cold {row['val_cold']:.4f}")
        obj, hp, _ = max(scores, key=lambda s: s[0])
        db.run("INSERT OR REPLACE INTO best_hp(variant, hp, objective, trials, data_id) VALUES (?,?,?,?,?)", (v, json.dumps(hp), obj, len(trials), data.id))
        db.commit()
        results[v] = {"hp": hp, "objective": round(obj, 4)}
        log.info(f"{v}: best {hp or 'defaults'} (objective {obj:.4f})")
    return results


def best_hp(db, cfg, name, family, data):
    """Tuned hyper-parameters: a model of tune.models uses its own; other variants inherit their family's main model (afhe / afhe_acc)."""
    for v in ((name,) if name in cfg.tune.models else (("afhe_acc",) if family == "acc" else ("afhe",))):
        r = db.one("SELECT hp FROM best_hp WHERE variant=? AND data_id=?", (v, data.id))
        if r is not None:
            return json.loads(r["hp"])
    return None


def tune(cfg, cfg_of, db, log, data, names):
    dev, results, t0 = pick_device(cfg, log), {}, time.time()
    plan = [(v, vc, sample_hps(vc, cfg.tune.trials)) for v, vc in ((v, cfg_of(v)) for v in names) if vc.family != "popularity"]
    total = sum(len(t) for _, _, t in plan)
    pb = bar(total=total, desc="tune", unit="trial")
    for v, vc, trials in plan:
        scores = []
        for i, hp in enumerate(trials):
            c = with_hp(vc, hp)
            key = run_key(c, hp, cfg.seed, "tune", data.id)
            row = db.one("SELECT val_warm, val_cold FROM runs WHERE key=? AND status='done'", (key,))
            if row is None:
                _, info = fit(c, data, dev, cfg.seed, desc=f"{v} trial {i + 1}/{len(trials)}")
                record_run(db, c, "tune", cfg.seed, i, hp, key, data.id, info)
                row = {"val_warm": info["val_warm"], "val_cold": info["val_cold"]}
            scores.append((row["val_warm"] + (row["val_cold"] if vc.family in COLD_AWARE else 0.0), hp))
            pb.update(1)
            log.info(f"{v} trial {i + 1}/{len(trials)} {hp or 'defaults'} -> val NDCG@10 warm {row['val_warm']:.4f} cold {row['val_cold']:.4f}")
        obj, hp = max(scores, key=lambda s: s[0])
        db.run("INSERT OR REPLACE INTO best_hp(variant, hp, objective, trials, data_id) VALUES (?,?,?,?,?)", (v, json.dumps(hp), obj, len(trials), data.id))
        db.commit()
        results[v] = {"hp": hp, "objective": round(obj, 4)}
        log.info(f"{v}: best {hp or 'defaults'} (objective {obj:.4f})")
    pb.close()
    log.info(f"tuning finished: {total} trials in {fmt_time(time.time() - t0)}")
    return results


def train(cfg, cfg_of, db, log, data, names, seeds):
    dev, n_new, t0 = pick_device(cfg, log), 0, time.time()
    plan = [(v, cfg_of(v)) for v in names]
    pb = bar(total=sum(1 if vc.family == "popularity" else len(seeds) for _, vc in plan), desc="train", unit="run")
    for v, vc in plan:
        hp = {} if vc.family == "popularity" else best_hp(db, cfg, v, vc.family, data)
        if hp is None:
            log.warn(f"{v}: no tuned hyper-parameters yet -> config defaults (run `python -m afhe tune` first)")
            hp = {}
        c = with_hp(vc, hp)
        for s in ([0] if vc.family == "popularity" else seeds):
            key = run_key(c, hp, s, "final", data.id)
            if db.one("SELECT id FROM runs WHERE key=? AND status='done'", (key,)) is None:
                lg = log.child(f"train {v} s{s}")
                model, info = fit(c, data, dev, s, lg, desc=f"{v} s{s}")
                record_run(db, c, "final", s, 0, hp, key, data.id, info, pack(model) if info["n_params"] else None)
                n_new += 1
                lg.info(f"done: best epoch {info['best_epoch']}, val NDCG@10 warm {info['val_warm']:.4f} cold {info['val_cold']:.4f} | {fmt_time(info['seconds'])}")
            pb.update(1)
    pb.close()
    log.info(f"training finished: {n_new} new runs in {fmt_time(time.time() - t0)}")
    return n_new
