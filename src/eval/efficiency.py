"""Efficiency report: parameters, inference latency (ms per candidate at batch; ms per user at batch 1), peak GPU MB,
train sec/epoch (from results of src.train.run). Latency does not depend on trained weights.
python -m src.eval.efficiency [--variants a b ...] [--n_batches 20] [--profile P]  -> <results>/efficiency.csv"""
import argparse, itertools, os, time
import pandas as pd, torch
from src.config import load_cfg, setup_hw
from src.data.loaders import get_loaders
from src.eval.report import load
from src.log import log, setup, step
from src.models import build



@torch.no_grad()
def bench(model, batches, dev):
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    for b in batches[:2]:
        model.score(b)  # warm-up
    sync()
    t = time.perf_counter()
    for b in batches:
        model.score(b)
    sync()
    return time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--profile")
    ap.add_argument("--variants", nargs="*", help="default: experiments.efficiency_variants")
    ap.add_argument("--n_batches", type=int, help="default: experiments.efficiency_batches")
    a = ap.parse_args()
    cfg0 = load_cfg(a.config, a.profile)
    setup("efficiency", cfg0)
    variants, n_batches = a.variants or cfg0["experiments"]["efficiency_variants"], a.n_batches or cfg0["experiments"]["efficiency_batches"]
    dev = setup_hw(cfg0)
    sp, _, _, te = get_loaders(cfg0)
    full = list(itertools.islice(te, n_batches))
    batches = [{k: v.to(dev) for k, v in b.items()} for b in full]
    one = [{k: v[i:i + 1] for k, v in batches[0].items()} for i in range(min(50, len(batches[0]["u"])))]
    n_cand = sum(len(b["u"]) * b["cand"].shape[1] for b in batches)
    spe = {}
    for r in load(cfg0["paths"]["results"]):
        if r.get("sec_per_epoch") is not None:  # baselines (popularity, content, random) are not trained: no epoch time
            spe.setdefault(r["model"], []).append(r["sec_per_epoch"])
    rows = []
    for v in variants:
        cfg = load_cfg(a.config, a.profile, v)
        with step(f"benchmark {v}"):
            model = build(cfg["_model"], cfg, sp).to(dev).eval()
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t_b, t_1 = bench(model, batches, dev), bench(model, one, dev)
            rows.append({"variant": v, "params": sum(p.numel() for p in model.parameters()),
                         "ms_per_candidate": 1000 * t_b / n_cand, "ms_per_user_bs1": 1000 * t_1 / len(one),
                         "peak_gpu_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if dev == "cuda" else None,
                         "train_sec_per_epoch": sum(spe[v]) / len(spe[v]) if v in spe else None})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg0["paths"]["results"], "efficiency.csv"), index=False)
    log("\n" + df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
