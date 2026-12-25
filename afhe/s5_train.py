"""STAGE 5  TRAIN + TUNE  (thesis 7.9, appendix B)
Training: one instance per (user, history prefix, next item); loss = cross-entropy of the fused score over [positive + negatives]
plus, for AFHE, auxiliary branch losses (lambda_aux) and a gate-entropy term (lambda_entropy). AFHE and the fusion baselines use
simulated cold start (items masked with probability p_cold, history IDs with p_hist) and LightGCN edge dropout.
Tuning: the same random-search budget on validation for every model (objective = warm + cold validation NDCG@10); the best
hyper-parameters are stored per model. Final runs: every variant x seed with its tuned hyper-parameters. Runs and weights live in the DB."""
import dataclasses, io, json, time, types
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C
from .compute import pick_device
from .config import fingerprint
from .constants import COLD, COLLABORATIVE, WARM_IDS
from .metrics import rank_instances, summarize
from .progress import bar, fmt_time
from .checkpoint import Checkpoints
from .s2_protocol import subsample_users, with_validation
from .s4_models import Fused, build_model

HP_SECTION = {"lr": "train", "weight_decay": "train", "p_cold": "train", "edge_dropout": "train", "lambda_aux": "train",
              "lambda_entropy": "train", "loss": "train", "dropout": "model", "d_f": "model", "weight_floor": "model", "p_delta": "train", "distill": "train"}
APPLIES = {"seq": {"lr", "weight_decay", "dropout", "d_f"}, "lightgcn": {"lr", "weight_decay", "d_f", "edge_dropout"},
           "concat": {"lr", "weight_decay", "dropout", "d_f", "edge_dropout", "p_cold"}, "proto": set(HP_SECTION) - {"loss", "p_delta", "distill"},
           "afhe": {"lr", "weight_decay", "dropout", "d_f", "p_delta", "distill", "weight_floor", "lambda_entropy"},
           "acc": {"lr", "weight_decay", "dropout", "d_f", "edge_dropout", "lambda_aux", "weight_floor"}, "popularity": set(), "knn": set(), "prior": set(),
           "coldgen": {"lr", "weight_decay", "dropout", "d_f", "p_cold"}, "tailctx": {"lr", "weight_decay", "dropout", "d_f"}, "unisrec": {"lr", "weight_decay", "dropout", "d_f"}}
NO_TRAIN = ("popularity", "knn")            # no parameters: one run (seed 0)
NO_TUNE = NO_TRAIN + ("prior",)             # no hyper-parameters worth tuning
COLD_AWARE = ("afhe", "proto", "concat", "coldgen", "unisrec")  # families designed for cold start: tuned on warm + cold validation; all others on warm validation only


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
        u, y, h, e, off = [], [], [], [], 0
        for user, tr in p.train:
            for t in range(1, len(tr)):
                u.append(user), y.append(tr[t]), h.append(tr[max(0, t - L):t]), e.append(off + t)
            off += len(tr)   # edge ids follow the order of the training edges of the graph (s4_models.ExpertNet / JointNet)
        assert u, "no training instances"
        self.u, self.y, self.h, self.e = np.array(u, np.int64), np.array(y, np.int64), np.zeros((len(u), L), np.int64), np.array(e, np.int64)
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
        self.pools = [x for x in (np.where((p.segment == k) & warm)[0] for k in WARM_IDS) if len(x)]
        q = np.zeros(p.n_items + 1)                                     # sampling probability of every item (for the logQ correction of ablation L1)
        q[self.uni] += mix / len(self.uni)
        for pool in self.pools:
            q[pool] += (1 - mix) / len(self.pools) / len(pool)
        self.log_q = np.log(np.maximum(q, 1e-12)).astype(np.float32)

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
    ce = lambda x: F.cross_entropy(x if mask is None else x.masked_fill(mask, float("-inf")), target, label_smoothing=t.label_smoothing)
    if t.loss == "bpr":                                   # OB1 / AO18: pairwise ranking loss against the sampled negatives (column 0 = the positive)
        loss = -F.logsigmoid(score[:, :1] - score[:, 1:]).mean()
    elif t.loss == "bce":                                 # pointwise: positive vs sampled negatives
        loss = -(F.logsigmoid(score[:, 0]).mean() + F.logsigmoid(-score[:, 1:]).mean())
    else:
        loss = ce(score)
    if cfg.family in ("afhe", "proto", "acc") and parts is not None and parts["g"] is not None:
        if t.lambda_aux > 0:
            loss = loss + t.lambda_aux * sum(ce(s) for s in parts["S"])
        if t.lambda_entropy > 0:  # keeps the gate from collapsing onto one branch
            g = parts["g"]
            loss = loss + t.lambda_entropy * (g * torch.log(g + 1e-9)).sum(-1).mean()
    if parts is not None and parts.get("aux") is not None:           # distillation loss of the generator / context baselines
        loss = loss + t.gen_weight * parts["aux"]
    return loss


def _expert_loss(model, parts, cfg, target, mask, sup):
    """Stage 1 of thesis 7.9: every expert and the prior has its OWN full-softmax cross-entropy (no gate in the loss, so no expert is rewarded through it).
    The collaborative expert learns only from supervision edges (`sup`, the leak-free split); + penalty on delta and distillation of mu (7.4)."""
    t = cfg.train
    ce = lambda x, y: F.cross_entropy(x.masked_fill(mask, float("-inf")), y)
    loss = 0.0
    for k, s in zip(model.K, parts["S"]):
        loss = loss + ((ce(s[sup], target[sup]) if sup.any() else 0.0) if k == COLLABORATIVE and sup is not None else ce(s, target))
    if parts["b"] is not None:
        loss = loss + ce(parts["b"][1:].expand_as(parts["S"][0]), target)
    loss = loss + t.rho * model.delta_penalty()
    return loss + t.distill * model.distill_loss(parts) if model.repr == "shrinkage" and t.distill > 0 else loss


def _val(model, data, cfg, dev):
    """Warm / cold validation NDCG@train.select_k by full ranking (cold = target without training interactions)."""
    v, k = data.p.val, cfg.train.select_k
    r, cold = rank_instances(model, v, data, dev, cfg.eval.batch_users), data.p.segment[[t for _, _, t in v]] == COLD
    key = {"ndcg": f"ndcg@{k}", "recall": f"recall@{k}", "mrr": "mrr"}[cfg.train.select]                  # OB6: the selection metric
    f = lambda x: summarize(x, [k])[key] if len(x) else 0.0
    return {"warm": f(r[~cold]), "cold": f(r[cold])}


def _params(model):
    names = {n for n, _ in model.named_parameters()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def _state(model, opt, best, bad, info, ep, spent):
    """What an epoch checkpoint of `fit` holds (the format of checkpoints written before afhe/checkpoint.py is the same)."""
    return {"model": _params(model), "opt": opt.state_dict(), "best": best, "bad": bad, "hist": info["history"], "best_epoch": info["best_epoch"], "ep": ep, "spent": spent}


def fit(cfg, data, dev, seed, log=None, desc="", db=None, key=None, epochs=None, validate=True):
    """Train one model; the best epoch (warm-validation NDCG@10, early stopping) is restored. With db + key, an epoch checkpoint is kept in the
    database and an interrupted job continues from it. epochs / validate=False: train a fixed number of epochs without validation (the item-blocked
    fold experts of stage 1 reuse the epoch count chosen for the base experts). Returns (model, info)."""
    torch.manual_seed(seed)
    t, t0 = cfg.train, time.time()
    E = epochs or t.epochs
    model = build_model(cfg, data, bare=True).to(dev)
    params = [q for q in model.parameters() if q.requires_grad]
    info = {"n_params": int(sum(q.numel() for q in params)), "history": [], "best_epoch": 0}
    if not params:  # popularity
        v = _val(model, data, cfg, dev)
        return model, {**info, "val_warm": v["warm"], "val_cold": v["cold"], "seconds": time.time() - t0}
    opt = torch.optim.AdamW(params, lr=t.lr, weight_decay=t.weight_decay)
    inst, neg, N, sim = Instances(data.p, data.L), Negatives(data.p, t.neg_uniform_mix, seed), data.p.n_items, cfg.family in COLD_AWARE
    best, bad, start, spent = {"warm": -1.0, "cold": 0.0, "state": None}, 0, 1, 0.0
    full = t.loss == "full" or getattr(model, "staged", False)        # experts of the staged scheme always use the full softmax
    not_train = torch.from_numpy(data.p.counts[1:] == 0).to(dev)[None, :]   # full softmax runs over TRAINING items only (no held-out item identity leaks)
    ck = Checkpoints(db, key, log)
    s = ck.load(dev)
    if s is not None:
        model.load_state_dict(s["model"], strict=False)
        opt.load_state_dict(s["opt"])
        best, bad, info["history"], info["best_epoch"], start, spent = s["best"], s["bad"], s["hist"], s["best_epoch"], s["ep"] + 1, s["spent"]
        if log:
            log.info(f"continuing from the epoch-{s['ep']} checkpoint")
    for ep in range(start, E + 1):
        if bad >= t.patience:
            break
        # every random choice of an epoch is a function of (seed, epoch): a resumed epoch sees the batches, negatives and masks it would have seen without the interruption
        torch.manual_seed(seed * 1_000_003 + ep)
        neg.rng = np.random.default_rng([seed, ep, 1])
        e0, order, tot, nb = time.time(), np.random.default_rng([seed, ep]).permutation(len(inst)), 0.0, 0
        model.train()
        opt.zero_grad()
        # leak-free edge split (thesis 7.5): in every epoch a random message set builds the graph, the remaining edges supervise the collaborative expert
        keep = torch.rand(len(model.graph.eu), device=dev) < cfg.model.message_frac if getattr(model, "leakfree", False) else None
        pb = bar(total=-(-len(order) // t.batch_size), desc=f"{time.strftime('%H:%M:%S')} [{log.stage if log else 'train'}] {desc} epoch {ep}/{E}", unit="batch", leave=False)
        for si, s in enumerate(range(0, len(order), t.batch_size)):
            idx = order[s:s + t.batch_size]
            users, hist, pos = inst.batch(idx, dev)
            sup = None if keep is None else ~keep[torch.from_numpy(inst.e[idx]).to(dev)]
            cold = None
            if sim and t.p_cold > 0:
                cold = (torch.rand(N + 1, device=dev) < t.p_cold).float()
                cold[0] = 0
            step = types.SimpleNamespace(cold=cold, p_hist=t.p_hist if sim else 0.0, edge_dropout=t.edge_dropout, keep=keep, p_delta=t.p_delta if getattr(model, "staged", False) else 0.0)
            if full:
                score, parts = model(users, hist, None, step)                       # [B, N] over all items
                loss = _expert_loss(model, parts, cfg, pos - 1, not_train, sup) if getattr(model, "staged", False) else _loss(score, parts, cfg, pos - 1, not_train)
            else:
                cand = torch.cat([pos[:, None], torch.from_numpy(neg.sample(inst.y[idx], t.n_neg)).to(dev)], 1)
                score, parts = model(users, hist, cand, step)
                if t.logq:                                                           # sampled softmax with logQ correction: a negative is sampled with probability q
                    score = torch.cat([score[:, :1], score[:, 1:] - torch.from_numpy(neg.log_q).to(dev)[cand[:, 1:]]], 1)
                loss = _loss(score, parts, cfg, torch.zeros(len(idx), dtype=torch.long, device=dev), None)
            (loss / cfg.compute.accum_steps).backward()
            if (si + 1) % cfg.compute.accum_steps == 0 or s + t.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(params, t.clip)
                opt.step()
                opt.zero_grad()
            tot, nb = tot + float(loss.item()), nb + 1
            pb.update(1)
            pb.set_postfix(loss=f"{tot / nb:.4f}")
        pb.close()
        epoch_sec = time.time() - e0
        v = _val(model, data, cfg, dev) if validate else {"warm": 0.0, "cold": 0.0}
        info["history"].append({"epoch": ep, "loss": tot / nb, "warm": v["warm"], "cold": v["cold"], "sec": epoch_sec})
        improved = not validate or v["warm"] > best["warm"]
        if improved:
            best, bad, info["best_epoch"] = {**v, "state": _params(model)}, 0, ep
        else:
            bad += 1
        if log:
            el = spent + time.time() - t0
            validation = f"val {t.select}@{t.select_k} warm {v['warm']:.4f} cold {v['cold']:.4f}" if validate else "validation disabled"
            status = f"best epoch {info['best_epoch']}" + (", improved" if improved else f", patience {bad}/{t.patience}")
            log.info(f"{desc} epoch {ep}/{E} | loss {tot / max(nb, 1):.4f} | {validation} | {nb} batches, {nb / max(epoch_sec, 1e-9):.2f} batch/s | {epoch_sec:.1f}s | {status} | "
                     f"elapsed {fmt_time(el)}, ETA {fmt_time(el / max(ep, 1) * max(0, E - ep))}")
        ck.save(_state(model, opt, best, bad, info, ep, spent + time.time() - t0), ep)
    model.load_state_dict(best["state"], strict=False)
    return model, {**info, "val_warm": best["warm"], "val_cold": best["cold"], "seconds": spent + time.time() - t0}


# ---------------------------------------------------------------- storage
def pack(model):
    buf = io.BytesIO()
    torch.save(_params(model), buf)
    return buf.getvalue()


def train_view(data, cfg):
    """The data a model is trained on: all users, or the random user fraction of the data-scale study (train.user_frac, thesis 8.7)."""
    return data if cfg.train.user_frac >= 1 else dataclasses.replace(data, p=subsample_users(data.p, cfg.train.user_frac, cfg.seed))


def refit_data(data):
    """`data` with the validation targets added to the training sequences (thesis 6.3)."""
    return dataclasses.replace(data, p=with_validation(data.p))


def fit_refit(cfg, data, dev, seed, info, model, log=None, db=None, key=None):
    """Thesis 6.3: after model selection on validation, the model is refit on training + validation for the test run, for the epoch count chosen on validation.
    The staged model keeps the gate trained out-of-fold and refits only the experts. Returns the refit model (None when the model has no parameters)."""
    if not info["n_params"]:
        return None
    net, _ = fit(cfg, refit_data(data), dev, seed, log, "refit", db, f"{key}/refit" if key else None, epochs=max(info["best_epoch"], 1), validate=False)
    return Fused(net, model.fuser) if hasattr(model, "fuser") else net


def record_run(db, cfg, kind, seed, trial, hp, key, data_id, info, blob=None, refit_blob=None):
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
        if refit_blob is not None:                  # b"" = a refit model without weights (popularity, kNN): restore rebuilds it from the refit data
            db.run("INSERT INTO refit_models(run_id, bytes, data) VALUES (?,?,?)", (rid, len(refit_blob), refit_blob))
    return rid


def has_refit(db, run_id):
    return db.scalar("SELECT 1 FROM refit_models WHERE run_id=?", (run_id,)) is not None


def restore(db, run_id, data, dev="cpu", refit=False):
    """Rebuild a trained model from the database (config snapshot + stored weights) -> (model in eval mode, cfg). refit=True: the model refit on training +
    validation (thesis 6.3), built on the refit data."""
    cfg = C.from_json(db.scalar("SELECT c.json FROM runs r JOIN config c ON c.id = r.config_id WHERE r.id=?", (run_id,)))
    data = train_view(data, cfg)
    model = (build_model(cfg, refit_data(data), base_data=data) if refit else build_model(cfg, data)).to(dev)
    blob = db.scalar(f"SELECT data FROM {'refit_models' if refit else 'models'} WHERE run_id=?", (run_id,))
    if blob:
        sd = torch.load(io.BytesIO(blob), map_location=dev)
        missing = {n for n, _ in model.named_parameters()} - set(sd)
        assert not missing, f"stored weights incomplete: {sorted(missing)[:3]}"
        model.load_state_dict(sd, strict=False)
    return model.eval(), cfg


# ---------------------------------------------------------------- stage entry points
def execute(db, c, data, dev, kind, seed, trial, hp, key, log=None, desc=""):
    """Train one job and store its run (+ weights for final runs); the epoch checkpoint is dropped once the run is stored."""
    from .s5_fuse import fit_staged
    data = train_view(data, c)
    model, info = (fit_staged if c.train.scheme == "staged" and c.family in ("afhe", "acc") else fit)(c, data, dev, seed, log, desc, db, key)
    final, refit_blob = kind == "final", None
    if final and c.train.refit:
        refit = fit_refit(c, data, dev, seed, info, model, log, db, key)
        refit_blob = b"" if refit is None else pack(refit)
    record_run(db, c, kind, seed, trial, hp, key, data.id, info, pack(model) if final and info["n_params"] else None, refit_blob)
    Checkpoints(db, key).drop()               # a staged job keeps one checkpoint per step (key/base, key/f0 ..., key/gate/...)


def run_job(cfg, db, log, data, job):
    """Entry point of an isolated worker process (python -m afhe fit): cfg already carries the variant and any --set."""
    c = with_hp(cfg, job["hp"])
    key = run_key(c, job["hp"], job["seed"], job["kind"], data.id)
    assert key == job["key"], "worker configuration differs from the parent (different --profile / --set?)"
    desc = f"{cfg.variant} {'trial ' + str(job['trial'] + 1) if job['kind'] == 'tune' else 's' + str(job['seed'])}"
    execute(db, c, data, pick_device(cfg, log), job["kind"], job["seed"], job["trial"], job["hp"], key, log.child("tune" if job["kind"] == "tune" else "train"), desc)


def submit(cfg, db, log, data, dev, v, c, kind, seed, trial, hp, key, spawn, desc):
    """Run one job in-process, or (spawn) in a fresh process that is retried if it crashes. The result is read back from the database."""
    if spawn is None or c.family in NO_TRAIN:
        return execute(db, c, data, dev, kind, seed, trial, hp, key, log.child(log.stage), desc)
    for attempt in range(1 + cfg.compute.retries):
        if spawn(v, {"kind": kind, "seed": seed, "trial": trial, "hp": hp, "key": key}) and db.one("SELECT 1 FROM runs WHERE key=? AND status='done'", (key,)):
            return
        log.warn(f"{desc}: the job crashed (attempt {attempt + 1}/{1 + cfg.compute.retries}); retrying from its last epoch checkpoint")
    raise RuntimeError(f"{desc}: failed {1 + cfg.compute.retries} times; finished work is kept, fix the cause and run the same command again")


def _eta(done, ran, total, t0):
    return f"{done}/{total} done, est. {fmt_time((time.time() - t0) / ran * (total - done))} left" if ran else f"{done}/{total} done"


def best_hp(db, cfg, name, family, data):
    """Tuned hyper-parameters: a model of tune.models uses its own; other variants inherit their family's main model (afhe / afhe_acc)."""
    for v in ((name,) if name in cfg.tune.models else ({"acc": "afhe_acc", "proto": "proto", "concat": "concat_fusion"}.get(family, "afhe"),)):
        r = db.one("SELECT hp FROM best_hp WHERE variant=? AND data_id=?", (v, data.id))
        if r is not None:
            return json.loads(r["hp"])
    return None


def tune(cfg, cfg_of, db, log, data, names, spawn=None):
    dev, results, t0 = pick_device(cfg, log), {}, time.time()
    plan = [(v, vc, sample_hps(vc, cfg.tune.trials)) for v, vc in ((v, cfg_of(v)) for v in names) if vc.family not in NO_TUNE]
    total, done, ran = sum(len(t) for _, _, t in plan), 0, 0
    pb = bar(total=total, desc="tune", unit="trial") if spawn is None else None
    for v, vc, trials in plan:
        scores = []
        for i, hp in enumerate(trials):
            c = with_hp(vc, hp)
            key = run_key(c, hp, cfg.seed, "tune", data.id)
            row = db.one("SELECT val_warm, val_cold FROM runs WHERE key=? AND status='done'", (key,))
            if row is None:
                submit(cfg, db, log, data, dev, v, c, "tune", cfg.seed, i, hp, key, spawn, f"{v} trial {i + 1}/{len(trials)}")
                row, ran = db.one("SELECT val_warm, val_cold FROM runs WHERE key=? AND status='done'", (key,)), ran + 1
            done += 1
            scores.append((row["val_warm"] + (row["val_cold"] if vc.family in COLD_AWARE else 0.0), hp))
            if pb:
                pb.update(1)
            log.info(f"{v} trial {i + 1}/{len(trials)} {hp or 'defaults'} -> val NDCG@10 warm {row['val_warm']:.4f} cold {row['val_cold']:.4f} | {_eta(done, ran, total, t0)}")
        obj, hp = max(scores, key=lambda s: s[0])
        db.run("INSERT OR REPLACE INTO best_hp(variant, hp, objective, trials, data_id) VALUES (?,?,?,?,?)", (v, json.dumps(hp), obj, len(trials), data.id))
        db.commit()
        results[v] = {"hp": hp, "objective": round(obj, 4)}
        log.info(f"{v}: best {hp or 'defaults'} (objective {obj:.4f})")
    if pb:
        pb.close()
    log.info(f"tuning finished: {total} trials ({ran} run now, {total - ran} already stored) in {fmt_time(time.time() - t0)}")
    return results


def train(cfg, cfg_of, db, log, data, names, seeds, spawn=None):
    dev, n_new, t0 = pick_device(cfg, log), 0, time.time()
    plan = [(v, cfg_of(v)) for v in names]
    total, done = sum(1 if vc.family in NO_TRAIN else len(seeds) for _, vc in plan), 0
    pb = bar(total=total, desc="train", unit="run") if spawn is None else None
    for v, vc in plan:
        hp = {} if vc.family in NO_TUNE else best_hp(db, cfg, v, vc.family, data)
        if hp is None:
            log.warn(f"{v}: no tuned hyper-parameters yet -> config defaults (run `python -m afhe tune` first)")
            hp = {}
        c = with_hp(vc, hp)
        for s in ([0] if vc.family in NO_TRAIN else seeds):
            key = run_key(c, hp, s, "final", data.id)
            if db.one("SELECT id FROM runs WHERE key=? AND status='done'", (key,)) is None:
                submit(cfg, db, log, data, dev, v, c, "final", s, 0, hp, key, spawn, f"{v} s{s}")
                r = db.one("SELECT best_epoch, val_warm, val_cold, seconds FROM runs WHERE key=?", (key,))
                n_new += 1
                log.info(f"{v} s{s} done: best epoch {r['best_epoch']}, val NDCG@10 warm {r['val_warm']:.4f} cold {r['val_cold']:.4f} | {fmt_time(r['seconds'])} | {_eta(done + 1, n_new, total, t0)}")
            done += 1
            if pb:
                pb.update(1)
    if pb:
        pb.close()
    log.info(f"training finished: {n_new} new runs in {fmt_time(time.time() - t0)}")
    return n_new
