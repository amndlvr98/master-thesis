"""Generic trainer (sampled-softmax CE, positive at index 0). Checkpoints every epoch; auto-resumes.
Run: python -m src.train.run --model sasrec|mamba|lightgcn|afhe | --variant <name from Part C of configs/config.yaml> [--seed 1] [--tag x] [--debug] [--config f.yaml]
Out: <ckpt>/<run>/{best,last,model}.pt (model.pt = weights + config + metrics) and <results>/<run>.json (val/test metrics, sec/epoch). Paths are logged."""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn.functional as F, yaml
from src.config import load_cfg, setup_hw
from src.log import log, setup
from src.manifest import collect, data_id, log_manifest, save_manifest
from src.models.checkpoint import save_model
from tqdm import tqdm
from src.data.loaders import get_loaders
from src.eval.metrics import evaluate, fmt
from src.models import build


def ckpt_dir(cfg, run):
    d = cfg["paths"]["ckpt"]
    if d.startswith("/content") and not os.path.exists("/content"):  # Colab path, but running locally
        d = "checkpoints"
    d = os.path.join(d, run)
    os.makedirs(d, exist_ok=True)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--model")
    ap.add_argument("--profile")  # cpu|gtx950|colab|full|quick, see Part B of configs/config.yaml
    ap.add_argument("--variant")  # variant name (Part C of configs/config.yaml)
    ap.add_argument("--set", nargs="*", default=[])  # key.sub=value overrides
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    assert a.model or a.variant, "give --model or --variant"
    cfg = load_cfg(a.config, a.profile, a.variant, a.set)
    a.model = cfg.get("_model", a.model)
    if a.seed is not None:
        cfg["seed"] = a.seed
    seed = cfg["seed"]
    t_start = time.time()
    run = f"{a.variant or a.model}{a.tag}_s{seed}" + ("-debug" if a.debug else "")
    setup(run, cfg)
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    dev = setup_hw(cfg)
    T, k = cfg["train"], cfg["eval"]["k"]
    hw = cfg["hw"]
    use_amp, acc = hw["amp"] and dev == "cuda", max(1, hw["accum_steps"])
    ac = lambda: torch.autocast("cuda", dtype=torch.float16, enabled=use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    log(f"profile={cfg['profile']} batch={T['batch_size']}x{acc} amp={use_amp} grad_ckpt={hw['grad_ckpt']} "
          f"max_users={cfg['data']['max_users']} seq={cfg['data']['max_seq_len']} epochs={T['epochs']}")
    run = f"{a.variant or a.model}{a.tag}_s{seed}" + ("-debug" if a.debug else "")
    sp, tl, vl, tel = get_loaders(cfg)
    model = build(a.model, cfg, sp).to(dev)
    log(f"model {a.model}: {sum(p.numel() for p in model.parameters()):,} parameters")
    man = collect(cfg, sp, run, {"params": sum(p.numel() for p in model.parameters())})
    save_manifest(cfg, man)
    log_manifest(cfg, man)
    opt = torch.optim.Adam(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    cd = ckpt_dir(cfg, run)
    log(f"checkpoint folder: {os.path.abspath(cd)}")
    last, bestp = os.path.join(cd, "last.pt"), os.path.join(cd, "best.pt")
    ep0, best, bad, best_ep, times, hist = 0, -1.0, 0, 0, [], []
    did = data_id(sp)
    if os.path.exists(last):
        s = torch.load(last, map_location=dev)
        try:
            if s.get("data_id", did) != did:
                raise RuntimeError("checkpoint was made for different data")
            model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
            ep0, best, bad, best_ep, times = s["ep"], s["best"], s["bad"], s["best_ep"], s["times"]
            hist = s.get("hist", [])
            log(f"resumed from epoch {ep0} (best val ndcg {best:.4f} at epoch {best_ep})")
        except (RuntimeError, ValueError) as e:  # stale checkpoint (data or config changed): never crash, start clean
            log(f"WARNING: cannot resume from {last} ({str(e)[:80]}) -> stale checkpoint; training from scratch")
            model = build(a.model, cfg, sp).to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
            ep0, best, bad, best_ep, times, hist = 0, -1.0, 0, 0, [], []
    epochs = 2 if a.debug else T["epochs"]
    for ep in range(ep0 + 1, epochs + 1):
        if bad >= T["patience"]:
            log(f"early stop (best epoch {best_ep}, val ndcg {best:.4f})")
            break
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        nb = min(20, len(tl)) if a.debug else len(tl)
        opt.zero_grad(set_to_none=True)
        bar = tqdm(total=nb, desc=f"ep {ep}/{epochs} train", leave=False, mininterval=1)
        for i, b in enumerate(tl):
            if i >= nb:
                break
            b = {x: v.to(dev) for x, v in b.items()}
            b["cand"] = torch.cat([b["pos"][:, None], b["neg"]], 1)
            with ac():
                loss = F.cross_entropy(model.score(b).float(), torch.zeros(len(b["u"]), dtype=torch.long, device=dev))
            scaler.scale(loss / acc).backward()
            if (i + 1) % acc == 0 or i + 1 == nb:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"])
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot, n = tot + loss.item(), n + 1
            bar.update(1)
            if n % 10 == 0:
                bar.set_postfix(loss=f"{tot / n:.4f}")
        bar.close()
        times.append(time.time() - t0)
        msg = f"ep {ep} loss {tot / n:.4f} t {times[-1]:.0f}s"
        if dev == "cuda":
            msg += f" gpu {torch.cuda.max_memory_allocated() / 1e9:.2f}GB"
        sc, r = None, None
        if ep % T["eval_every"] == 0:
            model.eval()
            with ac():
                r = evaluate(model.score, vl, sp, k, dev, desc="validate")
            sc = r[f"ndcg@{k}/all"]
            msg += f" | val ndcg {sc:.4f} hr {r[f'hr@{k}/all']:.4f}"
            if sc > best:
                best, bad, best_ep = sc, 0, ep
                torch.save(model.state_dict(), bestp)
                log(f"  saved best model: epoch {ep}, val ndcg {sc:.4f} -> {os.path.abspath(bestp)}")
            else:
                bad += 1
        hist.append({"epoch": ep, "loss": tot / n, "sec": times[-1], "val_ndcg": sc, "val_hr": r[f"hr@{k}/all"] if r else None})
        log(msg)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best,
                    "bad": bad, "best_ep": best_ep, "times": times, "hist": hist, "data_id": did}, last)
    if os.path.exists(bestp):
        model.load_state_dict(torch.load(bestp, map_location=dev))
    model.eval()
    with ac():
        val = evaluate(model.score, vl, sp, k, dev, desc="final val")
        test, raw = evaluate(model.score, tel, sp, k, dev, raw=True, desc="final test")
    log("VAL:  " + fmt(val, k))
    log("TEST: " + fmt(test, k))
    mp = save_model(os.path.join(cd, "model.pt"), model, cfg, run=run, model_family=a.model, variant=a.variant, seed=seed,
                    best_epoch=best_ep, val=val, test=test, data_id=did)  # self-describing: weights + config + metrics
    ck = {n: os.path.abspath(p) for n, p in (("best", bestp), ("last", last), ("model", mp)) if os.path.exists(p)}
    log("MODEL SAVED: " + ", ".join(f"{n}={p} ({os.path.getsize(p) / 1e6:.1f} MB)" for n, p in ck.items()))
    os.makedirs(cfg["paths"]["results"], exist_ok=True)
    np.savez(os.path.join(cfg["paths"]["results"], f"{run}_test.npz"), **raw)  # per-user ranks/segments
    with open(os.path.join(cfg["paths"]["results"], f"{run}.json"), "w") as f:
        json.dump({"run": run, "model": a.variant or a.model, "seed": seed, "debug": a.debug, "best_epoch": best_ep, "epochs_run": len(times),
                   "sec_per_epoch": float(np.mean(times)) if times else None, "val": val, "test": test,
                   "history": hist, "manifest": man, "checkpoint": ck}, f, indent=1, default=str)
    log(f"DONE {run} | total {(time.time() - t_start) / 60:.1f} min | best epoch {best_ep} | results saved")


if __name__ == "__main__":
    main()
