"""STAGE 5b  STAGED TRAINING  (thesis 7.9, contribution I1)   used for every model with `train.scheme: staged` (family afhe, acc)
Stage 1  experts S, Q, C and the prior b: trained on the base split, and once more for each of K item-blocked folds with ALL interactions of the fold's
         items removed (no positives, no graph edges, lambda = 0; the items stay in histories as content-only tokens), for the epoch count chosen on validation.
Stage 2  the gate / calibration / prior weights (`s4_models.Fuser`) are trained with a full-softmax cross-entropy on OUT-OF-FOLD scores: validation targets scored by the base
         experts + pseudo-cold targets (training positives of fold f scored by the experts that never saw fold f). The reliability tables rho_k(count bin) come
         from the same scores. fuse.crossfit false = ablation G5: the gate sees in-sample scores of the final experts (training instances) instead.
Stage 3  the operating point gamma* is chosen in stage 6 (`s6_eval`), on validation, against the strongest baseline (thesis 7.10)."""
import dataclasses, time, types
import numpy as np
import torch
import torch.nn.functional as F
from .checkpoint import Checkpoints
from .constants import COLLABORATIVE
from .metrics import pad_batch
from .progress import bar
from .s4_models import BIN_EDGES, Fused, Fuser, bin_of


def item_folds(p, K, seed):
    """Fold id per item, stratified by training count: warm items sorted by count (random tie-break) and dealt round-robin; -1 = not a training item."""
    rng = np.random.default_rng(seed)
    warm = np.where(p.counts > 0)[0]
    order = warm[np.lexsort((rng.random(len(warm)), p.counts[warm]))]
    fold = np.full(p.n_items + 1, -1, np.int64)
    fold[order] = np.arange(len(order)) % K
    return fold


def fold_data(data, fold, f):
    """The training data without the items of fold f: sequences, counts and user counts are recomputed, so the fold experts have truly never seen them."""
    p = data.p
    train = [(u, tr[fold[tr] != f]) for u, tr in p.train]
    train = [(u, tr) for u, tr in train if len(tr) >= 2]
    ucount = np.zeros_like(p.ucount)
    for u, tr in train:
        ucount[u] = len(tr)
    counts = np.bincount(np.concatenate([tr for _, tr in train]), minlength=p.n_items + 1).astype(np.int64)
    return dataclasses.replace(data, p=dataclasses.replace(p, train=train, counts=counts, ucount=ucount))


def train_examples(p, L, select, cap, rng):
    """[(user, history, target)] of the training instances with select(target) true, a random subset of at most `cap`."""
    pos = [(u, t) for u, tr in p.train for t in range(1, len(tr)) if select(tr[t])]
    keep = rng.choice(len(pos), cap, replace=False) if len(pos) > cap else range(len(pos))
    tr = dict(p.train)
    return [(pos[i][0], tr[pos[i][0]][max(0, pos[i][1] - L):pos[i][1]], int(tr[pos[i][0]][pos[i][1]])) for i in keep]


def _batches(srcs, B, rng):
    out = [(net, ex[s:s + B]) for net, ex in srcs for s in range(0, len(ex), B)]
    return [out[i] for i in rng.permutation(len(out))]


def _parts(net, chunk, data, dev, mask_frac=0.0):
    """Frozen-expert outputs for one batch of gate targets. mask_frac > 0 masks that share of the items as cold (random input masking, ablation G6)."""
    users, hist = pad_batch(chunk, data.L, dev)
    step = None
    if mask_frac > 0:
        cold = (torch.rand(data.p.n_items + 1, device=dev) < mask_frac).float()
        cold[0] = 0
        step = types.SimpleNamespace(cold=cold, edge_dropout=0.0, keep=None, p_delta=0.0)
    with torch.no_grad():
        _, parts = net(users, hist, None, step)
    tgt = torch.tensor([t for _, _, t in chunk], device=dev)
    seen = torch.zeros(len(chunk), data.p.n_items + 1, dtype=torch.bool, device=dev).scatter_(1, hist, True)[:, 1:]
    return parts, hist, tgt, seen


@torch.no_grad()
def fill_rho(fuser, srcs, data, dev, B, rng, mask_frac=0.0):
    """Out-of-fold reliability of every expert per count bin: mean reciprocal rank of the target (thesis 7.7). Bins with < 5 targets use the global mean."""
    K = len(fuser.K)
    s, c = torch.zeros(len(BIN_EDGES) + 1, K, device=dev), torch.zeros(len(BIN_EDGES) + 1, K, device=dev)
    for net, chunk in _batches(srcs, B, rng):
        parts, _, tgt, seen = _parts(net, chunk, data, dev, mask_frac)
        bn = bin_of(parts["cnt"][tgt])
        for j, k in enumerate(fuser.K):
            sk = parts["S"][j].masked_fill(seen, float("-inf"))
            rank = (sk > sk.gather(1, (tgt - 1)[:, None])).sum(1).float()
            ok = (parts["cnt"][tgt] > 0).float() if k == COLLABORATIVE else torch.ones_like(rank)   # the collaborative expert has no evidence for a cold target
            s[:, j].index_add_(0, bn, ok / (rank + 1))
            c[:, j].index_add_(0, bn, ok)
    glob = s.sum(0) / c.sum(0).clamp(min=1)
    fuser.rho.copy_(torch.where(c >= 5, s / c.clamp(min=1), glob.expand_as(s)))


def _loss(fuser, net, chunk, data, dev, lam_h, mask_frac=0.0):
    parts, hist, tgt, seen = _parts(net, chunk, data, dev, mask_frac)
    s0, x, g = fuser(parts, hist)
    loss = F.cross_entropy((s0 + fuser.gamma * x).masked_fill(seen, float("-inf")), tgt - 1)
    return loss + lam_h * (g * torch.log(g + 1e-9)).sum(-1).mean() if lam_h > 0 and g is not None else loss


def _fit_gate(cfg, data, train, held, dev, seed, epochs, patience, log, ck=None):
    """Train a fresh Fuser on `train` for at most `epochs` epochs. Its reliability tables come from `train` only. With `held` and a patience the best epoch on the
    held-out targets is restored. -> (fuser, [held-out cross-entropy after every epoch]).
    Resumable (`ck`, afhe/checkpoint.py): the state is saved every `fuse.checkpoint_every` batches and after every epoch; the order of the batches of epoch e is a function of
    (seed, e), so a restart continues at the exact batch. A finished step is stored as `done` and returned without any work."""
    f, ck = cfg.fuse, ck or Checkpoints(None, None)
    torch.manual_seed(seed)
    fuser = Fuser(cfg, data).to(dev)
    state = ck.load(dev)
    if state is not None and state.get("done"):
        fuser.load_state_dict(state["fuser"])
        return fuser.eval(), state["curve"]
    if state is None:
        fill_rho(fuser, train, data, dev, f.batch_users, np.random.default_rng(seed), f.mask_frac)
    params = [q for q in fuser.parameters() if q.requires_grad]
    if cfg.model.gate == "rrf" or not params:
        return fuser.eval(), []
    opt, lam_h = torch.optim.Adam(params, lr=f.lr), cfg.train.lambda_entropy
    best, bad, curve, first_epoch, first_batch = (float("inf"), {k: v.detach().clone() for k, v in fuser.state_dict().items()}), 0, [], 1, 0
    if state is not None:
        fuser.load_state_dict(state["fuser"])
        opt.load_state_dict(state["opt"])
        best, bad, curve, first_epoch, first_batch = state["best"], state["bad"], state["curve"], state["ep"], state["batch"]
        if log:
            log.info(f"gate: continuing at epoch {first_epoch}, batch {first_batch}")
    snapshot = lambda ep, batch: ck.save({"fuser": fuser.state_dict(), "opt": opt.state_dict(), "best": best, "bad": bad, "curve": curve, "ep": ep, "batch": batch}, ep)
    for ep in range(first_epoch, epochs + 1):
        if patience and held and bad >= patience:
            break
        fuser.train()
        torch.manual_seed(seed * 1_000_003 + ep)
        order = _batches(train, f.batch_users, np.random.default_rng([seed, ep]))
        skip = first_batch if ep == first_epoch else 0
        pb = bar(total=len(order), desc=f"{time.strftime('%H:%M:%S')} gate epoch {ep}/{epochs}", unit="batch", leave=False)
        pb.update(skip)
        for i, (net, chunk) in enumerate(order):
            if i < skip:
                continue
            opt.zero_grad()
            _loss(fuser, net, chunk, data, dev, lam_h, f.mask_frac).backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.train.clip)
            opt.step()
            pb.update(1)
            if f.checkpoint_every and (i + 1) % f.checkpoint_every == 0 and i + 1 < len(order):
                snapshot(ep, i + 1)
        pb.close()
        fuser.eval()
        with torch.no_grad():
            losses = [float(_loss(fuser, net, chunk, data, dev, 0.0)) for net, chunk in _batches(held, f.batch_users, np.random.default_rng([seed, ep, 9])) if len(chunk)]
        curve.append(float(np.mean(losses)) if losses else 0.0)
        if patience and held:
            best, bad = ((curve[-1], {k: v.detach().clone() for k, v in fuser.state_dict().items()}), 0) if curve[-1] < best[0] else (best, bad + 1)
        if log:
            log.info(f"gate epoch {ep}/{epochs}: held-out cross-entropy {curve[-1]:.4f}")
        snapshot(ep + 1, 0)
    if patience and held:
        fuser.load_state_dict(best[1])
    ck.save({"done": True, "fuser": fuser.state_dict(), "curve": curve}, len(curve))
    return fuser.eval(), curve


def _by_user(srcs, k, K, seed):
    """Split the gate targets into (train, held-out) for inner fold k of K; all targets of one user stay together."""
    part = lambda ex, keep: [e for e in ex if ((e[0] * 2654435761 + seed) % K == k) == keep]
    return [(net, part(ex, False)) for net, ex in srcs], [(net, part(ex, True)) for net, ex in srcs]


def _subsample(srcs, cap, seed):
    """At most `cap` targets in total, the same share of every source (reproducible): the cross-validation that picks the epoch count does not need all of them."""
    total = sum(len(ex) for _, ex in srcs)
    if not cap or total <= cap:
        return srcs
    rng = np.random.default_rng([seed, 5])
    return [(net, [ex[i] for i in np.sort(rng.choice(len(ex), int(round(len(ex) * cap / total)), replace=False))] if len(ex) else ex) for net, ex in srcs]


def train_fuser(cfg, data, srcs, dev, seed, log, ck=None):
    """Stage 2. srcs = [(frozen expert net, [(user, history, target)])]. `ck` = the checkpoints of the gate step; every part below has its own child key.
    fuse.inner_folds >= 2 (thesis 7.9): an inner K-fold over (at most `fuse.cv_examples` of) the gate targets, split by user, trains `fuse.cv_epochs` epochs per fold and picks the number
    of epochs with the lowest mean held-out cross-entropy; the final gate is then trained on all targets for that many epochs. Otherwise a share `fuse.holdout` is held out for early stopping."""
    f, ck = cfg.fuse, ck or Checkpoints(None, None)
    rng = np.random.default_rng(seed)
    for net, _ in srcs:
        net.eval()
    if f.inner_folds >= 2 and cfg.model.gate != "rrf":
        cv, curves = _subsample(srcs, f.cv_examples, seed), []
        for k in range(f.inner_folds):
            train, held = _by_user(cv, k, f.inner_folds, seed)
            curves.append(_fit_gate(cfg, data, train, held, dev, seed + k, f.cv_epochs, None, log, ck.child(f"cv{k}"))[1])
        mean = np.mean(curves, 0)
        epochs = int(np.argmin(mean)) + 1
        if log:
            log.info(f"gate: inner {f.inner_folds}-fold cross-validation picks {epochs} of {f.cv_epochs} epochs (held-out cross-entropy {mean[epochs - 1]:.4f})")
        return _fit_gate(cfg, data, srcs, [], dev, seed, epochs, None, log, ck.child("final"))[0]
    tr, ho = [], []
    for net, ex in srcs:
        perm, k = rng.permutation(len(ex)), int(len(ex) * f.holdout)
        ho.append((net, [ex[i] for i in perm[:k]]))
        tr.append((net, [ex[i] for i in perm[k:]]))
    fuser, curve = _fit_gate(cfg, data, tr, ho, dev, seed, f.epochs, f.patience, log, ck.child("holdout"))
    if log and curve:
        log.info(f"gate: held-out cross-entropy {min(curve):.4f} after {len(curve)} epochs")
    return fuser


def fit_staged(cfg, data, dev, seed, log=None, desc="", db=None, key=None):
    """-> (Fused model, info) like s5_train.fit. Expert checkpoints are kept per sub-key (key/base, key/f0 ...), so a crash resumes from the last finished net."""
    from .s5_train import _val, fit
    f, p = cfg.fuse, data.p
    sub = lambda s: f"{key}/{s}" if key else None
    base, info = fit(cfg, data, dev, seed, log, f"{desc} experts", db, sub("base"))
    base.eval()
    t1 = time.time()
    rng, srcs = np.random.default_rng(seed), []
    if f.crossfit:
        fold = item_folds(p, f.folds, seed)
        for k in range(f.folds):
            net, _ = fit(cfg, fold_data(data, fold, k), dev, seed + 1 + k, log, f"{desc} fold {k + 1}/{f.folds}", db, sub(f"f{k}"), epochs=max(info["best_epoch"], 1), validate=False)
            srcs.append((net, train_examples(p, data.L, lambda i, k=k: fold[i] == k, f.max_examples // f.folds, rng)))
        srcs.append((base, list(p.val)))
    else:
        srcs.append((base, train_examples(p, data.L, lambda i: True, f.max_examples, rng)))
    if log:
        log.info(f"gate training on {sum(len(e) for _, e in srcs):,} {'out-of-fold' if f.crossfit else 'in-sample'} targets")
    fuser = train_fuser(cfg, data, srcs, dev, seed, log, Checkpoints(db, key).child("gate"))
    model = Fused(base, fuser).eval()
    v = _val(model, data, cfg, dev)
    n_gate = sum(q.numel() for q in fuser.parameters() if q.requires_grad)
    return model, {**info, "val_warm": v["warm"], "val_cold": v["cold"], "n_params": info["n_params"] + n_gate, "seconds": info["seconds"] + time.time() - t1}
