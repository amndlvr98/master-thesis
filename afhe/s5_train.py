"""STAGE 5  TRAIN + TUNE  (thesis 7.9, appendix B)
Training: one instance per (user, history prefix, next item); loss = cross-entropy of the fused score over [positive + negatives]
plus, for AFHE, auxiliary branch losses (lambda_aux) and a gate-entropy term (lambda_entropy). AFHE and the fusion baselines use
simulated cold start (items masked with probability p_cold, history IDs with p_hist) and LightGCN edge dropout.
Tuning: the same random-search budget on validation for every model (objective = warm + cold validation NDCG@10); the best
hyper-parameters are stored per model. Final runs: every variant x seed with its tuned hyper-parameters. Runs and weights live in the DB."""
import io, json, os, sys, tempfile, time, types
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C
from .compute import pick_device
from .config import fingerprint
from .constants import COLD, COLLABORATIVE, WARM_IDS
from .metrics import rank_instances, summarize
from .progress import bar, fmt_time
from .s4_models import build_model

HP_SECTION = {"lr": "train", "weight_decay": "train", "p_cold": "train", "edge_dropout": "train", "lambda_aux": "train",
              "lambda_entropy": "train", "loss": "train", "dropout": "model", "d_f": "model", "weight_floor": "model", "p_delta": "train", "distill": "train"}
APPLIES = {"seq": {"lr", "weight_decay", "dropout", "d_f", "loss"}, "lightgcn": {"lr", "weight_decay", "d_f", "edge_dropout", "loss"},
           "concat": {"lr", "weight_decay", "dropout", "d_f", "edge_dropout", "p_cold"}, "proto": set(HP_SECTION) - {"loss", "p_delta", "distill"},
           "afhe": {"lr", "weight_decay", "dropout", "d_f", "p_delta", "distill", "weight_floor", "lambda_entropy"},
           "acc": {"lr", "weight_decay", "dropout", "d_f", "edge_dropout", "lambda_aux", "weight_floor", "loss"}, "popularity": set(), "knn": set(), "prior": set()}
NO_TRAIN = ("popularity", "knn")            # no parameters: one run (seed 0)
NO_TUNE = NO_TRAIN + ("prior",)             # no hyper-parameters worth tuning
COLD_AWARE = ("afhe", "proto", "concat")  # families designed for cold start: tuned on warm + cold validation; all others on warm validation only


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
    """Stable identity for one actual experiment, independent of the requested job list.

    train.variants and train.seeds are scheduling lists, not properties of a model
    run. Including them in the fingerprint made adding one variant invalidate every
    existing run. The individual seed is already included explicitly below.
    """
    identity = C.clone(cfg)
    identity.train.variants = []
    identity.train.seeds = []
    return fingerprint(identity, "data", "protocol", "embed", "model", "train",
                       extra=[cfg.family, cfg.variant, hp, seed, kind, data_id])


def completed_run(db, cfg, hp, seed, kind, data_id):
    """Find a complete matching run, including records written with the old fingerprint.

    Old versions included train.variants / train.seeds in the key. Recompute the
    canonical key from each candidate's saved config so those completed runs remain
    reusable after upgrading this code. Final parameterized runs must have weights.
    """
    key = run_key(cfg, hp, seed, kind, data_id)

    def usable(row):
        return kind != "final" or not row["n_params"] or db.scalar(
            "SELECT 1 FROM models WHERE run_id=?", (row["id"],))

    rows = db.all(
        "SELECT id, n_params, val_warm, val_cold FROM runs WHERE key=? AND status='done' ORDER BY id DESC",
        (key,))
    for row in rows:
        if usable(row):
            return row

    # Compatibility path: find old rows whose only identity difference was the
    # orchestration list. Keep the original result and normalize its key in place.
    candidates = db.all(
        "SELECT r.id, r.n_params, r.val_warm, r.val_cold, r.seed, r.kind, r.hp, c.json AS config_json "
        "FROM runs r JOIN config c ON c.id=r.config_id "
        "WHERE r.variant=? AND r.kind=? AND r.seed=? AND r.data_id=? "
        "AND r.status='done' ORDER BY r.id DESC",
        (cfg.variant, kind, seed, data_id))
    for row in candidates:
        try:
            saved_cfg = C.from_json(row["config_json"])
            saved_hp = json.loads(row["hp"] or "{}")
            matches = run_key(saved_cfg, saved_hp, row["seed"], row["kind"], data_id) == key
        except (KeyError, TypeError, ValueError):
            matches = False
        if matches and usable(row):
            db.run("UPDATE runs SET key=? WHERE id=?", (key, row["id"]))
            db.commit()
            return db.one("SELECT id, n_params, val_warm, val_cold FROM runs WHERE id=?", (row["id"],))
    return None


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
    if cfg.family in ("afhe", "proto", "acc") and parts is not None and parts["g"] is not None:
        if t.lambda_aux > 0:
            loss = loss + t.lambda_aux * sum(ce(s) for s in parts["S"])
        if t.lambda_entropy > 0:  # keeps the gate from collapsing onto one branch
            g = parts["g"]
            loss = loss + t.lambda_entropy * (g * torch.log(g + 1e-9)).sum(-1).mean()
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
    """Warm / cold validation NDCG@10 by full ranking (cold = target without training interactions)."""
    v = data.p.val
    r, cold = rank_instances(model, v, data, dev, cfg.eval.batch_users), data.p.segment[[t for _, _, t in v]] == COLD
    f = lambda x: summarize(x, [10])["ndcg@10"] if len(x) else 0.0
    return {"warm": f(r[~cold]), "cold": f(r[cold])}


def _params(model):
    names = {n for n, _ in model.named_parameters()}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}


def _save_ckpt(db, key, ep, model, opt, best, bad, info, spent, rng, neg):
    """Persist a complete epoch boundary, including optimizer and RNG state.

    Restoring RNG state is essential: otherwise a resumed epoch sequence silently
    changes its shuffles, negative samples, and stochastic model operations.
    """
    state = {
        "version": 2, "model": _params(model), "opt": opt.state_dict(),
        "best": best, "bad": bad, "hist": info["history"],
        "best_epoch": info["best_epoch"], "ep": ep, "spent": spent,
        "numpy_rng": rng.bit_generator.state,
        "negative_rng": neg.rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    buf = io.BytesIO()
    torch.save(state, buf)
    db.run("INSERT OR REPLACE INTO ckpt(key, epoch, data) VALUES (?,?,?)", (key, ep, buf.getvalue()))
    db.commit()


def fit(cfg, data, dev, seed, log=None, desc="", db=None, key=None, epochs=None, validate=True, monitor_validation=False):
    """Train one model; the best epoch (warm-validation NDCG@10, early stopping) is restored. With db + key, an epoch checkpoint is kept in the
    database and an interrupted job continues from it. epochs / validate=False: train a fixed schedule without validation-based early stopping.
    monitor_validation=True reports warm/cold NDCG@10 for fixed-schedule fold experts without using it for checkpoint selection. Returns (model, info)."""
    torch.manual_seed(seed)
    t, rng, t0 = cfg.train, np.random.default_rng(seed), time.time()
    E = epochs or t.epochs
    model = build_model(cfg, data, bare=True).to(dev)
    params = [q for q in model.parameters() if q.requires_grad]
    info = {"n_params": int(sum(q.numel() for q in params)), "history": [], "best_epoch": 0}
    if not params:  # popularity
        v = _val(model, data, cfg, dev)
        return model, {**info, "val_warm": v["warm"], "val_cold": v["cold"], "seconds": time.time() - t0}
    opt = torch.optim.Adam(params, lr=t.lr, weight_decay=t.weight_decay)
    inst, neg, N, sim = Instances(data.p, data.L), Negatives(data.p, t.neg_uniform_mix, seed), data.p.n_items, cfg.family in COLD_AWARE
    best, bad, start, spent = {"warm": -1.0, "cold": 0.0, "state": None}, 0, 1, 0.0
    full = t.loss == "full" or getattr(model, "staged", False)        # experts of the staged scheme always use the full softmax
    not_train = torch.from_numpy(data.p.counts[1:] == 0).to(dev)[None, :]   # full softmax runs over TRAINING items only (no held-out item identity leaks)
    # Both validation-selected runs and fixed-schedule fold experts resume from
    # epoch boundaries. Fold checkpoints are not "best model" snapshots: they
    # preserve the current model/optimizer so the exact remaining schedule runs.
    resume_ckpt = bool(db is not None and key)
    ck = db.one("SELECT data FROM ckpt WHERE key=?", (key,)) if resume_ckpt else None
    if ck is not None:
        s = torch.load(io.BytesIO(ck["data"]), map_location=dev)
        model.load_state_dict(s["model"], strict=False)
        opt.load_state_dict(s["opt"])
        best, bad, info["history"], info["best_epoch"], start, spent = s["best"], s["bad"], s["hist"], s["best_epoch"], s["ep"] + 1, s["spent"]
        # Older checkpoints remain readable; new checkpoints resume the random
        # streams as well as weights and optimizer moments.
        if "numpy_rng" in s:
            rng.bit_generator.state = s["numpy_rng"]
            neg.rng.bit_generator.state = s["negative_rng"]
            torch.set_rng_state(s["torch_rng"].cpu())
            if s.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([state.cpu() for state in s["cuda_rng"]])
        if log:
            log.info(f"continuing from the epoch-{s['ep']} checkpoint")
    epoch_pb = bar(total=E, desc=f"{desc} epochs", unit="epoch", leave=True, position=0, level="epoch")
    if start > 1:
        epoch_pb.update(start - 1)
    for ep in range(start, E + 1):
        if bad >= t.patience:
            break
        e0, order, tot, nb = time.time(), rng.permutation(len(inst)), 0.0, 0
        model.train()
        opt.zero_grad()
        # leak-free edge split (thesis 7.5): in every epoch a random message set builds the graph, the remaining edges supervise the collaborative expert
        keep = torch.rand(len(model.graph.eu), device=dev) < cfg.model.message_frac if getattr(model, "leakfree", False) else None
        stage_label = log.stage if log is not None else "train"
        pb = bar(total=-(-len(order) // t.batch_size),
                 desc=f"{time.strftime('%H:%M:%S')} [{stage_label}] {desc} epoch {ep}/{E}",
                 unit="batch", leave=False, position=1, level="batch")
        for si, s in enumerate(range(0, len(order), t.batch_size)):
            idx = order[s:s + t.batch_size]
            users, hist, pos = inst.batch(idx, dev)
            sup = None if keep is None else ~keep[torch.from_numpy(inst.e[idx]).to(dev)]
            cold = None
            if sim and t.p_cold > 0:
                cold = (torch.rand(N + 1, device=dev) < t.p_cold).float()
                cold[0] = 0
            step = types.SimpleNamespace(cold=cold, p_hist=t.p_hist if sim else 0.0, edge_dropout=t.edge_dropout, keep=keep, p_delta=t.p_delta if getattr(model, "staged", False) else 0.0)
            # RTX 3090 (Ampere) supports BF16 tensor cores; BF16 avoids FP16 gradient scaling.
            amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" and getattr(cfg.compute, "amp", False) else nullcontext()
            with amp_ctx:
                if full:
                    score, parts = model(users, hist, None, step)                       # [B, N] over all items
                    loss = _expert_loss(model, parts, cfg, pos - 1, not_train, sup) if getattr(model, "staged", False) else _loss(score, parts, cfg, pos - 1, not_train)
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
            pb.set_postfix(loss=f"{tot / nb:.4f}")
        pb.close()
        epoch_sec = time.time() - e0
        v = _val(model, data, cfg, dev) if (validate or monitor_validation) else {"warm": 0.0, "cold": 0.0}
        info["history"].append({"epoch": ep, "loss": tot / nb, "warm": v["warm"], "cold": v["cold"], "sec": epoch_sec})
        if validate:
            if v["warm"] > best["warm"]:
                best, bad, info["best_epoch"] = {**v, "state": _params(model)}, 0, ep
                improved = True
            else:
                bad += 1
                improved = False
        else:
            # Fixed-schedule folds keep the final epoch in-place. Do not retain
            # an extra best-state copy; the resume checkpoint is saved separately.
            best = {**v, "state": None}
            info["best_epoch"] = ep
            improved = False
        if log:
            el = spent + time.time() - t0
            eta = el / max(ep, 1) * max(0, E - ep)
            rate = nb / max(epoch_sec, 1e-9)
            if validate:
                status = f"warm-best epoch {info['best_epoch']}" + (", improved" if improved else f", patience {bad}/{t.patience}")
            else:
                status = "fixed schedule; no validation-based checkpoint selection"
            if validate or monitor_validation:
                previous = info["history"][:-1]
                def metric_status(value, key_name):
                    prior = [h[key_name] for h in previous if h.get(key_name) is not None]
                    if not prior:
                        return "baseline"
                    delta = value - max(prior)
                    return f"{'improved' if delta > 1e-12 else 'not improved'} vs best ({delta:+.4f})"
                validation = (f"val NDCG@10 warm {v['warm']:.4f} ({metric_status(v['warm'], 'warm')}) "
                              f"cold {v['cold']:.4f} ({metric_status(v['cold'], 'cold')})")
                if monitor_validation and not validate:
                    validation += " [monitor only; fixed epochs]"
            else:
                validation = "validation disabled"
            log.info(f"{desc} epoch {ep}/{E} | loss {tot / max(nb, 1):.4f} | {validation} | "
                     f"{nb} batches, {rate:.2f} batch/s | {epoch_sec:.1f}s | {status} | "
                     f"elapsed {fmt_time(el)}, ETA {fmt_time(eta)}")
        if resume_ckpt:
            _save_ckpt(db, key, ep, model, opt, best, bad, info,
                       spent + time.time() - t0, rng, neg)
        epoch_pb.update(1)
    epoch_pb.close()
    if best["state"] is not None:
        model.load_state_dict(best["state"], strict=False)
    return model, {**info, "val_warm": best["warm"], "val_cold": best["cold"], "seconds": spent + time.time() - t0}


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
def execute(db, c, data, dev, kind, seed, trial, hp, key, log=None, desc=""):
    """Train one job and store its run (+ weights for final runs); the epoch checkpoint is dropped once the run is stored."""
    from .s5_fuse import fit_staged
    model, info = (fit_staged if c.train.scheme == "staged" and c.family in ("afhe", "acc") else fit)(c, data, dev, seed, log, desc, db, key)
    record_run(db, c, kind, seed, trial, hp, key, data.id, info, pack(model) if kind == "final" and info["n_params"] else None)
    db.run("DELETE FROM ckpt WHERE key=? OR key LIKE ?", (key, key + "/%"))     # staged jobs keep one checkpoint per expert net (key/base, key/f0 ...)
    db.commit()


def run_job(cfg, db, log, data, job):
    """Entry point of an isolated worker process (python -m afhe fit): cfg already carries the variant and any --set."""
    # The coordinator sends its fully resolved, hyper-parameter-applied config.
    # Reconstructing it from CLI flags can diverge (profiles, --set, environment,
    # and worker-only resource overrides), producing a false fingerprint mismatch.
    c = C.from_json(job.pop("_config")) if job.get("_config") else with_hp(cfg, job["hp"])
    key = run_key(c, job["hp"], job["seed"], job["kind"], data.id)
    assert key == job["key"], "worker configuration differs from the parent (different --profile / --set?)"
    desc = f"{cfg.variant} {'trial ' + str(job['trial'] + 1) if job['kind'] == 'tune' else 's' + str(job['seed'])}"
    execute(db, c, data, pick_device(cfg, log), job["kind"], job["seed"], job["trial"], job["hp"], key, log.child("tune" if job["kind"] == "tune" else "train"), desc)


def submit(cfg, db, log, data, dev, v, c, kind, seed, trial, hp, key, spawn, desc):
    """Run one job in-process, or (spawn) in a fresh process that is retried if it crashes. The result is read back from the database."""
    if spawn is None or c.family in NO_TRAIN:
        return execute(db, c, data, dev, kind, seed, trial, hp, key, log.child(log.stage), desc)
    # Serialize the exact config used to calculate key; workers must not
    # independently resolve profiles / overrides and accidentally drift.
    worker_job = {"kind": kind, "seed": seed, "trial": trial, "hp": hp,
                  "key": key, "_config": json.dumps(c)}
    for attempt in range(1 + cfg.compute.retries):
        if spawn(v, worker_job) and db.one("SELECT 1 FROM runs WHERE key=? AND status='done'", (key,)):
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


def _terminal_write(message):
    """Write a log line above tqdm bars on the coordinator-owned terminal."""
    try:
        from tqdm import tqdm
        tqdm.write(str(message), file=sys.stdout)
    except ImportError:
        print(message, flush=True)


def _isolated_worker(cfg, spawn, variant, job, desc):
    """Run one independent worker process, retrying from its DB checkpoint on failure."""
    for attempt in range(1 + cfg.compute.retries):
        try:
            if spawn(variant, job):
                return True
        except Exception as exc:
            _terminal_write(f"[afhe] {desc}: worker launch error: {exc!r}")
        # The worker process may have saved epoch checkpoints before it crashed.
        # The next attempt uses the same deterministic job key and resumes them.
        if attempt < cfg.compute.retries:
            _terminal_write(f"[afhe] {desc}: worker failed; retrying ({attempt + 2}/{1 + cfg.compute.retries})")
    return False


def _parallel_workers(cfg, spawn, jobs, parallel, log, progress=None):
    """Distribute pending jobs evenly across fixed worker lanes.

    Each lane runs its jobs sequentially, so no more than 'parallel' training
    subprocesses are alive. Round-robin assignment spreads variants/seeds
    across lanes while keeping each lane's job count within one. Only the
    coordinator touches its Db connection.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threading import Event, Lock, Thread
    progress_lock = Lock()
    if parallel < 1:
        raise ValueError("--parallel must be >= 1")
    if parallel > 1 and spawn is None:
        raise ValueError("parallel jobs require isolated worker processes; enable compute.isolate")

    lanes = [[] for _ in range(min(parallel, len(jobs)))]
    for index, item in enumerate(jobs):
        lanes[index % len(lanes)].append(item)
    log.info("balanced worker assignment: " + ", ".join(
        f"worker {i + 1}: {len(lane)} jobs" for i, lane in enumerate(lanes)))
    # Only the coordinator writes to the terminal. Each child appends structured
    # batch events to its lane's private file; this avoids cross-process TTY races.
    worker_bars = [{
        "epoch": bar(total=1, desc=f"worker {i + 1} epochs (starting)", unit="epoch",
                     position=2 * i + 1, leave=True, level="epoch"),
        "batch": bar(total=1, desc=f"worker {i + 1} batches (starting)", unit="batch",
                     position=2 * i + 2, leave=True, level="batch"),
    } for i, lane in enumerate(lanes)]

    def run_lane(worker_id, lane):
        failed, completed = [], []
        fd, progress_path = tempfile.mkstemp(prefix=f"afhe-worker-{worker_id}-", suffix=".jsonl")
        os.close(fd)
        stop_reader = Event()
        offset = 0

        def read_progress():
            nonlocal offset
            while True:
                lines = []
                try:
                    with open(progress_path, "r", encoding="utf-8") as stream:
                        stream.seek(offset)
                        lines = stream.readlines()
                        offset = stream.tell()
                except FileNotFoundError:
                    pass
                for line in lines:
                    try:
                        event = json.loads(line)
                    except (ValueError, TypeError):
                        continue
                    with progress_lock:
                        level = event.get("level", "batch")
                        if level == "status":
                            # Status records are appended by the coordinator only
                            # after the child exits. They follow all child events
                            # in the same file, so a late epoch update cannot erase
                            # the terminal state.
                            for pb in worker_bars[worker_id - 1].values():
                                total_now = 1
                                pb.reset(total=total_now)
                                pb.set_description_str(event["desc"])
                                pb.update(1)
                                pb.refresh()
                            continue
                        pb = worker_bars[worker_id - 1][level if level in ("epoch", "batch") else "batch"]
                        desc_now = event.get("desc", f"worker {worker_id}")
                        total_now = event.get("total") or 1
                        current = min(int(event.get("n", 0)), total_now)
                        if pb.desc != desc_now or pb.total != total_now or current < pb.n:
                            pb.reset(total=total_now)
                            pb.set_description_str(desc_now)
                        if current > pb.n:
                            pb.update(current - pb.n)
                        pb.refresh()
                if stop_reader.is_set() and not lines:
                    break
                stop_reader.wait(0.1)

        def report_status(message):
            # One append-only stream preserves ordering relative to child events.
            event = {"level": "status", "desc": message}
            with open(progress_path, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, separators=(",", ":")) + "\n")
                stream.flush()

        reader = Thread(target=read_progress, name=f"afhe-progress-{worker_id}", daemon=True)
        reader.start()
        try:
            for v, job, desc in lane:
                worker_job = dict(job, _progress_file=progress_path)
                ok = _isolated_worker(cfg, spawn, v, worker_job, desc)
                if ok:
                    completed.append(desc)
                    report_status(f"worker {worker_id}: finished {desc}")
                else:
                    failed.append(desc)
                    report_status(f"worker {worker_id}: FAILED {desc}")
                with progress_lock:
                    if progress is not None:
                        progress.update(1)
            # Leave a durable, visible terminal state on both bars for this lane.
            report_status(
                f"worker {worker_id}: {'finished' if not failed else 'finished with failures'} "
                f"({len(completed)}/{len(lane)} jobs)"
            )
            return {"failed": failed, "completed": completed}
        finally:
            stop_reader.set()
            reader.join(timeout=1)
            try:
                os.unlink(progress_path)
            except FileNotFoundError:
                pass

    failures = []
    try:
        with ThreadPoolExecutor(max_workers=len(lanes), thread_name_prefix="afhe-worker") as pool:
            futures = [pool.submit(run_lane, i + 1, lane) for i, lane in enumerate(lanes)]
            for future in as_completed(futures):
                try:
                    lane_result = future.result()
                    failures.extend(lane_result["failed"])
                    # Logger writes to the coordinator's SQLite connection.
                    # Never call it from a lane/reader thread.
                    for desc in lane_result["completed"]:
                        log.info(f"worker {desc} finished")
                    for desc in lane_result["failed"]:
                        log.warn(f"worker {desc} failed after retries")
                except Exception as exc:
                    failures.append(f"worker lane error: {exc!r}")
    finally:
        for worker_pair in worker_bars:
            for worker_bar in worker_pair.values():
                worker_bar.close()
    if failures:
        raise RuntimeError("parallel jobs failed after retries: " + ", ".join(failures))

def tune(cfg, cfg_of, db, log, data, names, spawn=None, parallel=1):
    dev, results, t0 = pick_device(cfg, log), {}, time.time()
    plan = [(v, vc, sample_hps(vc, cfg.tune.trials)) for v, vc in ((v, cfg_of(v)) for v in names) if vc.family not in NO_TUNE]
    total, done, ran = sum(len(t) for _, _, t in plan), 0, 0
    pb = bar(total=total, desc="tune", unit="trial")
    if parallel < 1:
        raise ValueError("--parallel must be >= 1")
    if parallel > 1 and spawn is None:
        raise ValueError("parallel tuning requires the CLI isolated-worker coordinator")

    # Build one global queue across all requested models. This keeps every worker
    # busy even when one model has fewer trials than the configured worker count.
    scores_by_variant = {v: [] for v, _, _ in plan}
    pending = []
    for v, vc, trials in plan:
        for i, hp in enumerate(trials):
            c = with_hp(vc, hp)
            key = run_key(c, hp, cfg.seed, "tune", data.id)
            row = completed_run(db, c, hp, cfg.seed, "tune", data.id)
            if row is not None:
                log.info(f"{v} trial {i + 1}/{len(trials)}: reusing completed tuning result")
                scores_by_variant[v].append((row["val_warm"] + (row["val_cold"] if vc.family in COLD_AWARE else 0.0), hp, row["val_warm"], row["val_cold"]))
                done += 1
                if pb:
                    pb.update(1)
                continue
            job = {"kind": "tune", "seed": cfg.seed, "trial": i, "hp": hp, "key": key}
            desc = f"{v} trial {i + 1}/{len(trials)}"
            if parallel > 1:
                pending.append((v, vc, c, hp, job, desc))
            else:
                submit(cfg, db, log, data, dev, v, c, "tune", cfg.seed, i, hp, key, spawn, desc)
                row = completed_run(db, c, hp, cfg.seed, "tune", data.id)
                if row is None:
                    raise RuntimeError(f"{desc}: worker exited without saving a completed tuning result")
                ran += 1
                done += 1
                scores_by_variant[v].append((row["val_warm"] + (row["val_cold"] if vc.family in COLD_AWARE else 0.0), hp, row["val_warm"], row["val_cold"]))
                if pb:
                    pb.update(1)

    if pending:
        _parallel_workers(cfg, spawn, [(v, job, desc) for v, _, _, _, job, desc in pending], parallel, log, pb)
        for v, vc, c, hp, _, desc in pending:
            row = completed_run(db, c, hp, cfg.seed, "tune", data.id)
            if row is None:
                raise RuntimeError(f"{desc}: worker exited successfully but no completed result was saved")
            ran += 1
            done += 1
            scores_by_variant[v].append((row["val_warm"] + (row["val_cold"] if vc.family in COLD_AWARE else 0.0), hp, row["val_warm"], row["val_cold"]))

    for v, vc, trials in plan:
        scores = scores_by_variant[v]
        if len(scores) != len(trials):
            raise RuntimeError(f"{v}: expected {len(trials)} tuning results, found {len(scores)}")
        obj, hp, warm, cold = max(scores, key=lambda item: item[0])
        db.run("INSERT OR REPLACE INTO best_hp(variant, hp, objective, trials, data_id) VALUES (?,?,?,?,?)", (v, json.dumps(hp), obj, len(trials), data.id))
        db.commit()
        results[v] = {"hp": hp, "objective": round(obj, 4), "val_warm": round(warm, 4), "val_cold": round(cold, 4)}
        log.info(f"{v}: best {hp or 'defaults'} | objective {obj:.4f} | "
                 f"val NDCG@10 warm {warm:.4f} cold {cold:.4f}")
    if pb:
        pb.close()
    log.info(f"tuning finished: {total} trials ({ran} run now, {total - ran} already stored) in {fmt_time(time.time() - t0)}")
    return results


def train(cfg, cfg_of, db, log, data, names, seeds, spawn=None, parallel=1):
    dev, n_new, t0 = pick_device(cfg, log), 0, time.time()
    plan = [(v, cfg_of(v)) for v in names]
    total, done = sum(1 if vc.family in NO_TRAIN else len(seeds) for _, vc in plan), 0
    pb = bar(total=total, desc="train", unit="run")
    if parallel < 1:
        raise ValueError("--parallel must be >= 1")
    if parallel > 1 and spawn is None:
        raise ValueError("parallel training requires the CLI isolated-worker coordinator")
    pending = []
    for v, vc in plan:
        hp = {} if vc.family in NO_TUNE else best_hp(db, cfg, v, vc.family, data)
        if hp is None:
            log.warn(f"{v}: no tuned hyper-parameters yet -> config defaults (run `python -m afhe tune` first)")
            hp = {}
        c = with_hp(vc, hp)
        for seed in ([0] if vc.family in NO_TRAIN else seeds):
            key = run_key(c, hp, seed, "final", data.id)
            existing = completed_run(db, c, hp, seed, "final", data.id)
            if existing is not None:
                log.info(f"{v} s{seed}: matching completed run found; skipping training")
                done += 1
                if pb:
                    pb.update(1)
                continue
            desc = f"{v} s{seed}"
            job = {"kind": "final", "seed": seed, "trial": 0, "hp": hp, "key": key}
            if parallel > 1 and vc.family not in NO_TRAIN:
                pending.append((v, job, desc, c, hp, seed))
            else:
                submit(cfg, db, log, data, dev, v, c, "final", seed, 0, hp, key, spawn, desc)
                row = db.one("SELECT best_epoch, val_warm, val_cold, seconds FROM runs WHERE key=? AND status='done'", (key,))
                if row is None:
                    raise RuntimeError(f"{desc}: worker exited without saving a completed final run")
                n_new += 1
                done += 1
                log.info(f"{desc} done: best epoch {row['best_epoch']}, val NDCG@10 warm {row['val_warm']:.4f} cold {row['val_cold']:.4f} | {fmt_time(row['seconds'])} | {_eta(done, max(n_new, 1), total, t0)}")
                if pb:
                    pb.update(1)
    if pending:
        _parallel_workers(cfg, spawn, [(v, job, desc) for v, job, desc, _, _, _ in pending], parallel, log, pb)
        for _, _, desc, c, hp, seed in pending:
            row = completed_run(db, c, hp, seed, "final", data.id)
            if row is None:
                raise RuntimeError(f"{desc}: worker exited successfully but no completed final run was saved")
            n_new += 1
            done += 1
            key = run_key(c, hp, seed, "final", data.id)
            row = db.one("SELECT best_epoch, val_warm, val_cold, seconds FROM runs WHERE key=? AND status='done'", (key,))
            if row is None:
                raise RuntimeError(f"{desc}: completed worker result disappeared from the database")
            log.info(f"{desc} done: best epoch {row['best_epoch']}, val NDCG@10 warm {row['val_warm']:.4f} cold {row['val_cold']:.4f} "
                     f"| {fmt_time(row['seconds'])} | {_eta(done, max(n_new, 1), total, t0)}")
    if pb:
        pb.close()
    log.info(f"training finished: {done}/{total} runs complete ({n_new} new, {total - n_new} reused/skipped) in {fmt_time(time.time() - t0)}")
    return n_new

