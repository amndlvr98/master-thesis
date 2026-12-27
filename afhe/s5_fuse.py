"""STAGE 5b  STAGED TRAINING  (thesis 7.9, contribution I1)   used for every model with `train.scheme: staged` (family afhe, acc)
Stage 1  experts S, Q, C and the prior b: trained on the base split, and once more for each of K item-blocked folds with ALL interactions of the fold's
         items removed (no positives, no graph edges, lambda = 0; the items stay in histories as content-only tokens), for the epoch count chosen on validation.
Stage 2  the gate / calibration (`s4_models.Fuser`) is trained with a full-softmax cross-entropy on OUT-OF-FOLD scores: validation targets scored by the base
         experts + pseudo-cold targets (training positives of fold f scored by the experts that never saw fold f). The reliability tables rho_k(count bin) come
         from the same scores. fuse.crossfit false = ablation G5: the gate sees in-sample scores of the final experts (training instances) instead.
Stage 3  the operating point gamma* is chosen in stage 6 (`s6_eval`), on validation, against the strongest baseline (thesis 7.10)."""
import dataclasses, time
import numpy as np
import torch
import torch.nn.functional as F
from .constants import COLD, COLLABORATIVE
from .metrics import pad_batch
from .progress import bar, fmt_time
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


def _parts(net, chunk, data, dev):
    users, hist = pad_batch(chunk, data.L, dev)
    with torch.no_grad():
        _, parts = net(users, hist, None)
    tgt = torch.tensor([t for _, _, t in chunk], device=dev)
    seen = torch.zeros(len(chunk), data.p.n_items + 1, dtype=torch.bool, device=dev).scatter_(1, hist, True)[:, 1:]
    return parts, hist, tgt, seen


@torch.no_grad()
def fill_rho(fuser, srcs, data, dev, B, rng):
    """Out-of-fold reliability of every expert per count bin: mean reciprocal rank of the target (thesis 7.7). Bins with < 5 targets use the global mean."""
    K = len(fuser.K)
    s, c = torch.zeros(len(BIN_EDGES) + 1, K, device=dev), torch.zeros(len(BIN_EDGES) + 1, K, device=dev)
    for net, chunk in _batches(srcs, B, rng):
        parts, _, tgt, seen = _parts(net, chunk, data, dev)
        bn = bin_of(parts["cnt"][tgt])
        for j, k in enumerate(fuser.K):
            sk = parts["S"][j].masked_fill(seen, float("-inf"))
            rank = (sk > sk.gather(1, (tgt - 1)[:, None])).sum(1).float()
            ok = (parts["cnt"][tgt] > 0).float() if k == COLLABORATIVE else torch.ones_like(rank)   # the collaborative expert has no evidence for a cold target
            s[:, j].index_add_(0, bn, ok / (rank + 1))
            c[:, j].index_add_(0, bn, ok)
    glob = s.sum(0) / c.sum(0).clamp(min=1)
    fuser.rho.copy_(torch.where(c >= 5, s / c.clamp(min=1), glob.expand_as(s)))


def _loss(fuser, net, chunk, data, dev, lam_h):
    parts, hist, tgt, seen = _parts(net, chunk, data, dev)
    s0, x, g = fuser(parts, hist)
    loss = F.cross_entropy((s0 + fuser.gamma * x).masked_fill(seen, float("-inf")), tgt - 1)
    return loss + lam_h * (g * torch.log(g + 1e-9)).sum(-1).mean() if lam_h > 0 and g is not None else loss


def train_fuser(cfg, data, srcs, dev, seed, log, desc="", val_model=None):
    """Stage 2. srcs = [(frozen expert net, [(user, history, target)])]. A share `fuse.holdout` of every source is held out for early stopping."""
    f, rng = cfg.fuse, np.random.default_rng(seed)
    torch.manual_seed(seed)
    fuser = Fuser(cfg, data).to(dev)
    tr, ho = [], []
    for net, ex in srcs:
        net.eval()
        perm, k = rng.permutation(len(ex)), int(len(ex) * f.holdout)
        ho.append((net, [ex[i] for i in perm[:k]]))
        tr.append((net, [ex[i] for i in perm[k:]]))
    fill_rho(fuser, tr, data, dev, f.batch_users, rng)
    params = [q for q in fuser.parameters() if q.requires_grad]
    if cfg.model.gate == "rrf" or not params:
        if log:
            reason = "training-free RRF gate" if cfg.model.gate == "rrf" else "no trainable gate parameters"
            log.info(f"{desc} gate | mode={cfg.model.gate} | branches={','.join(fuser.K)} | "
                     f"optimizer parameters={0 if cfg.model.gate == 'rrf' else sum(q.numel() for q in params):,} | skipped optimization ({reason})")
        return fuser.eval()
    if val_model is None:
        raise ValueError("train_fuser requires the base expert as val_model for per-epoch warm/cold validation")
    from .s5_train import _val
    val_targets = data.p.val
    n_cold = sum(data.p.segment[t] == COLD for _, _, t in val_targets)
    n_warm = len(val_targets) - n_cold
    if log:
        log.info(f"{desc} gate setup | mode={cfg.model.gate} | branches={','.join(fuser.K)} | "
                 f"crossfit={bool(f.crossfit)} folds={f.folds if f.crossfit else 0} | "
                 f"gate train targets={sum(len(e) for _, e in tr):,} held-out targets={sum(len(e) for _, e in ho):,} | "
                 f"validation targets warm={n_warm:,} cold={n_cold:,} | "
                 f"optimizer parameters={sum(q.numel() for q in params):,}")
    opt, lam_h, bad = torch.optim.Adam(params, lr=f.lr), cfg.train.lambda_entropy, 0
    gate_t0 = time.time()
    best = (float("inf"), {k: v.detach().clone() for k, v in fuser.state_dict().items()})
    best_ep, epochs_run = 0, 0
    best_warm, best_cold = float("-inf"), float("-inf")
    epoch_pb = bar(total=f.epochs, desc=f"{desc} gate epochs", unit="epoch", level="epoch", position=0)
    for ep in range(1, f.epochs + 1):
        epoch_t0 = time.time()
        epochs_run = ep
        fuser.train()
        for net, chunk in bar(_batches(tr, f.batch_users, rng), desc=f"{desc} gate epoch {ep}/{f.epochs}", unit="batch", leave=False, level="batch", position=1):
            opt.zero_grad()
            _loss(fuser, net, chunk, data, dev, lam_h).backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.train.clip)
            opt.step()
        fuser.eval()
        with torch.no_grad():
            val = float(np.mean([float(_loss(fuser, net, chunk, data, dev, 0.0)) for net, chunk in _batches(ho, f.batch_users, rng) if len(chunk)] or [0.0]))
        if val < best[0]:
            best, bad, improved, best_ep = (val, {k: v.detach().clone() for k, v in fuser.state_dict().items()}), 0, True, ep
        else:
            bad, improved = bad + 1, False
        # Monitor true validation ranking quality every epoch. This is diagnostic
        # only; held-out CE remains the sole gate checkpoint/early-stopping metric.
        fuser.eval()
        val_metrics = _val(Fused(val_model, fuser).eval(), data, cfg, dev)
        warm_delta = val_metrics["warm"] - best_warm
        cold_delta = val_metrics["cold"] - best_cold
        warm_status = "baseline" if best_warm == float("-inf") else (
            f"improved vs best ({warm_delta:+.4f})" if warm_delta > 1e-12 else f"not improved vs best ({warm_delta:+.4f})")
        cold_status = "baseline" if best_cold == float("-inf") else (
            f"improved vs best ({cold_delta:+.4f})" if cold_delta > 1e-12 else f"not improved vs best ({cold_delta:+.4f})")
        best_warm = max(best_warm, val_metrics["warm"])
        best_cold = max(best_cold, val_metrics["cold"])
        if log:
            elapsed = time.time() - gate_t0
            eta = elapsed / ep * max(0, f.epochs - ep)
            status = (f"best held-out CE {best[0]:.4f}, improved; patience 0/{f.patience}"
                      if improved else f"best held-out CE {best[0]:.4f}, not improved; patience {bad}/{f.patience}")
            log.info(f"{desc} gate epoch {ep}/{f.epochs} | held-out CE {val:.4f} | {status} | "
                     f"val NDCG@10 warm {val_metrics['warm']:.4f} ({warm_status}) "
                     f"cold {val_metrics['cold']:.4f} ({cold_status}) [monitor only; CE selects checkpoint] | "
                     f"{time.time() - epoch_t0:.1f}s | elapsed {fmt_time(elapsed)}, ETA {fmt_time(eta)}")
        epoch_pb.update(1)
        if bad >= f.patience:
            break
    epoch_pb.close()
    fuser.load_state_dict(best[1])
    if log:
        stop_reason = "early stopping" if epochs_run < f.epochs else "epoch budget exhausted"
        log.info(f"{desc} gate finished | epochs run {epochs_run}/{f.epochs} | best epoch {best_ep} "
                 f"| best held-out CE {best[0]:.4f} | {stop_reason} | checkpoint selected by held-out CE")
    return fuser.eval()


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
            net, _ = fit(cfg, fold_data(data, fold, k), dev, seed + 1 + k, log, f"{desc} fold {k + 1}/{f.folds}", db, sub(f"f{k}"), epochs=max(info["best_epoch"], 1), validate=False, monitor_validation=True)
            srcs.append((net, train_examples(p, data.L, lambda i, k=k: fold[i] == k, f.max_examples // f.folds, rng)))
        srcs.append((base, list(p.val)))
    else:
        srcs.append((base, train_examples(p, data.L, lambda i: True, f.max_examples, rng)))
    if log:
        log.info(f"gate training on {sum(len(e) for _, e in srcs):,} {'out-of-fold' if f.crossfit else 'in-sample'} targets")
    fuser = train_fuser(cfg, data, srcs, dev, seed, log, desc, val_model=base)
    model = Fused(base, fuser).eval()
    v = _val(model, data, cfg, dev)
    if log:
        dw, dc = v["warm"] - info["val_warm"], v["cold"] - info["val_cold"]
        sw = "improved" if dw > 1e-12 else "not improved"
        sc = "improved" if dc > 1e-12 else "not improved"
        log.info(f"{desc} fused validation vs base experts | NDCG@10 warm {v['warm']:.4f} ({dw:+.4f}, {sw}) "
                 f"cold {v['cold']:.4f} ({dc:+.4f}, {sc})")
    n_gate = sum(q.numel() for q in fuser.parameters() if q.requires_grad)
    return model, {**info, "val_warm": v["warm"], "val_cold": v["cold"], "n_params": info["n_params"] + n_gate, "seconds": info["seconds"] + time.time() - t1}
