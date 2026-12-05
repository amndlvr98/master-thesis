"""Full-catalog ranking (every item is a candidate; the user's history items are excluded) + non-trained baselines.
  python -m src.eval.full_rank --variant afhe_LMG_adaptive [--seed 1] [--n_test 2000] [--bs 16]   (trained models, needs best.pt)
  python -m src.eval.full_rank --baseline popularity|content|random [--mode full|sampled]
Test users are subsampled (--n_test, same users for every model/seed) because full ranking is expensive.
Out: <results>/<run>_full.json + <run>_fullrank.npz (mode full) or <run>.json + <run>_test.npz (baselines, sampled)."""
import argparse, json, os
import numpy as np, torch
from tqdm import tqdm
from src.config import add_args, from_args, setup_hw
from src.data.loaders import get_loaders, load_split, pad
from src.eval.metrics import Evaluator, evaluate, fmt
from src.log import log, setup, step
from src.models import build
from src.manifest import collect, save_manifest
from src.models.baselines import BASELINES
from src.train.run import ckpt_dir


@torch.no_grad()
def evaluate_full(score_fn, sp, cfg, dev, n_test=None, bs=16, split="test", desc="full ranking"):
    L, k, N = cfg["data"]["max_seq_len"], cfg["eval"]["k"], sp["n_items"]
    rows = sp[split]
    if n_test and len(rows) > n_test:
        rows = [rows[i] for i in sorted(np.random.default_rng(cfg["eval"]["full_user_seed"]).choice(len(rows), n_test, replace=False))]
    ev = Evaluator(sp["counts"], sp["seg"], N, k)
    allc = torch.arange(1, N + 1, device=dev)
    for s in tqdm(range(0, len(rows), bs), desc=desc, leave=False):
        ch = rows[s:s + bs]
        B = len(ch)
        u = torch.tensor([r[0] for r in ch], device=dev)
        hist = torch.tensor([pad(r[1], L) for r in ch], device=dev)
        tgt = torch.tensor([r[2] for r in ch], device=dev)
        cand = allc[None].expand(B, N).contiguous()
        sc = score_fn({"u": u, "hist": hist, "cand": cand}).float()                  # [B, N]
        ts = sc.gather(1, (tgt - 1)[:, None])                                        # target score
        seen = torch.zeros(B, N + 1, dtype=torch.bool, device=dev)
        seen.scatter_(1, hist, True)                                                 # pads land in column 0
        sc = sc.scatter(1, (tgt - 1)[:, None], float("-inf")).masked_fill(seen[:, 1:], float("-inf"))
        ev.update(torch.cat([ts, sc], 1), torch.cat([tgt[:, None], cand], 1), torch.tensor(sp["seg"][tgt.cpu().numpy()]))
    return ev.result(), ev.raw()


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--variant")
    ap.add_argument("--baseline", choices=list(BASELINES))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", choices=["full", "sampled"], default="full")
    ap.add_argument("--n_test", type=int, help="default: eval.full_n_test (0 = all users)")
    ap.add_argument("--bs", type=int, help="default: eval.full_batch_size")
    a = ap.parse_args()
    assert a.variant or a.baseline, "give --variant or --baseline"
    assert not (a.variant and a.mode == "sampled"), "sampled results of trained models come from src.train.run"
    cfg0 = from_args(a)
    name = f"{a.baseline or a.variant}{a.tag}"
    setup(f"evalx_{name}_{a.mode}", cfg0)
    dev, k, rd = setup_hw(cfg0), cfg0["eval"]["k"], cfg0["paths"]["results"]
    os.makedirs(rd, exist_ok=True)
    for seed in ([a.seed] if a.seed else cfg0["eval"]["seeds"]):
        cfg = from_args(a)
        cfg["seed"] = seed
        run = f"{name}_s{seed}"
        if a.mode == "sampled":
            sp, _, _, te = get_loaders(cfg)
        else:
            sp = load_split(cfg)
        if a.baseline:
            score_fn = BASELINES[a.baseline](sp, cfg, dev)
        else:
            p = os.path.join(ckpt_dir(cfg, run), "best.pt")
            if not os.path.exists(p):
                log(f"skip {run}: no checkpoint {p}")
                continue
            model = build(cfg["_model"], cfg, sp).to(dev)
            model.load_state_dict(torch.load(p, map_location=dev))
            model.eval()
            score_fn = model.score
        man = collect(cfg, sp, f"{run}_{a.mode}", {"mode": a.mode})
        save_manifest(cfg, man)
        with step(f"{a.mode} evaluation {run}"):
            if a.mode == "full":
                res, raw = evaluate_full(score_fn, sp, cfg, dev, cfg["eval"]["full_n_test"] if a.n_test is None else a.n_test, a.bs or cfg["eval"]["full_batch_size"])
                out, npz = f"{run}_full.json", f"{run}_fullrank.npz"
            else:
                res, raw = evaluate(score_fn, te, sp, k, dev, raw=True, desc="sampled test")
                out, npz = f"{run}.json", f"{run}_test.npz"
        log(f"{run} [{a.mode}] " + fmt(res, k))
        np.savez(os.path.join(rd, npz), **raw)
        json.dump({"run": run, "model": name, "seed": seed, "debug": False, "mode": a.mode,
                   "n_eval": int(len(raw["rank"])), "test": res, "manifest": man},
                  open(os.path.join(rd, out), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
