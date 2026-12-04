"""Generic trainer (sampled-softmax CE, positive at index 0). Checkpoints every epoch; auto-resumes.
Run: python -m src.train.run --model sasrec|mamba|lightgcn|afhe | --variant <configs/ablations.yaml name> [--seed 1] [--tag x] [--debug] [--config f.yaml]
Out: <ckpt>/<run>/{last,best}.pt and results/<run>.json (val/test metrics, sec/epoch)."""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn.functional as F, yaml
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
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model")
    ap.add_argument("--variant")  # name in configs/ablations.yaml
    ap.add_argument("--set", nargs="*", default=[])  # key.sub=value overrides
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    assert a.model or a.variant, "give --model or --variant"
    ov = {}
    if a.variant:
        v = yaml.safe_load(open("configs/ablations.yaml"))[a.variant]
        a.model, ov = v["model"], dict(v.get("set", {}))
    ov.update({s.split("=", 1)[0]: yaml.safe_load(s.split("=", 1)[1]) for s in a.set})
    for key, val in ov.items():
        *ps, last = key.split(".")
        d = cfg
        for p_ in ps:
            d = d[p_]
        d[last] = val
    if a.seed is not None:
        cfg["seed"] = a.seed
    seed = cfg["seed"]
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T, k = cfg["train"], cfg["eval"]["k"]
    run = f"{a.variant or a.model}{a.tag}_s{seed}" + ("-debug" if a.debug else "")
    sp, tl, vl, tel = get_loaders(cfg)
    model = build(a.model, cfg, sp).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    cd = ckpt_dir(cfg, run)
    last, bestp = os.path.join(cd, "last.pt"), os.path.join(cd, "best.pt")
    ep0, best, bad, best_ep, times = 0, -1.0, 0, 0, []
    if os.path.exists(last):
        s = torch.load(last, map_location=dev)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
        ep0, best, bad, best_ep, times = s["ep"], s["best"], s["bad"], s["best_ep"], s["times"]
        print(f"resumed from epoch {ep0}")
    epochs = 2 if a.debug else T["epochs"]
    for ep in range(ep0 + 1, epochs + 1):
        if bad >= T["patience"]:
            break
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for i, b in enumerate(tl):
            if a.debug and i >= 20:
                break
            b = {x: v.to(dev) for x, v in b.items()}
            b["cand"] = torch.cat([b["pos"][:, None], b["neg"]], 1)
            loss = F.cross_entropy(model.score(b), torch.zeros(len(b["u"]), dtype=torch.long, device=dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), T["clip"])
            opt.step()
            tot, n = tot + loss.item(), n + 1
        times.append(time.time() - t0)
        msg = f"ep {ep} loss {tot / n:.4f} t {times[-1]:.0f}s"
        if ep % T["eval_every"] == 0:
            model.eval()
            r = evaluate(model.score, vl, sp, k, dev)
            sc = r[f"ndcg@{k}/all"]
            msg += f" | val ndcg {sc:.4f} hr {r[f'hr@{k}/all']:.4f}"
            if sc > best:
                best, bad, best_ep = sc, 0, ep
                torch.save(model.state_dict(), bestp)
            else:
                bad += 1
        print(msg, flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "ep": ep, "best": best,
                    "bad": bad, "best_ep": best_ep, "times": times}, last)
    if os.path.exists(bestp):
        model.load_state_dict(torch.load(bestp, map_location=dev))
    model.eval()
    val = evaluate(model.score, vl, sp, k, dev)
    test, raw = evaluate(model.score, tel, sp, k, dev, raw=True)
    print("TEST:", fmt(test, k))
    os.makedirs(cfg["paths"]["results"], exist_ok=True)
    np.savez(os.path.join(cfg["paths"]["results"], f"{run}_test.npz"), **raw)  # per-user ranks/segments
    with open(os.path.join(cfg["paths"]["results"], f"{run}.json"), "w") as f:
        json.dump({"run": run, "model": a.variant or a.model, "seed": seed, "debug": a.debug, "best_epoch": best_ep, "epochs_run": len(times),
                   "sec_per_epoch": float(np.mean(times)) if times else None, "val": val, "test": test}, f, indent=1)


if __name__ == "__main__":
    main()
