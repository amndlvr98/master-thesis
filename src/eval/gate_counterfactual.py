"""Counterfactual gate test: hide ALL graph evidence (every candidate treated as cold) and compare gate weights and NDCG.
Expected for a gate that really uses availability: g_G drops, g_L/g_M rise.
python -m src.eval.gate_counterfactual [--variant afhe_LMG_adaptive] [--seed 1] [--profile P]   -> <results>/gatecf_<run>.csv"""
import argparse, os
import numpy as np, pandas as pd, torch
from src.config import add_args, from_args, setup_hw
from src.data.loaders import get_loaders
from src.data.segments import SEGS
from src.eval.metrics import evaluate
from src.log import log, setup
from src.models import build
from src.train.run import ckpt_dir


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--variant", default="afhe_LMG_adaptive")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = from_args(a)
    cfg["seed"] = a.seed or cfg["eval"]["seeds"][0]
    run, k = f"{a.variant}{a.tag}_s{cfg['seed']}", cfg["eval"]["k"]
    setup(f"gatecf_{run}", cfg)
    dev = setup_hw(cfg)
    assert cfg["model"]["fusion"] == "adaptive", "needs an adaptive variant"
    sp, _, _, te = get_loaders(cfg)
    model = build(cfg["_model"], cfg, sp).to(dev)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir(cfg, run), "best.pt"), map_location=dev))
    model.eval()
    rows = []
    for cond in ("normal", "graph_hidden"):
        model.force_cold = cond == "graph_hidden"
        acc = {"g": np.zeros(3), "n": 0}

        def fn(b):
            s, g = model.fuse(b)
            acc["g"] += g.sum((0, 1)).cpu().numpy()
            acc["n"] += g.shape[0] * g.shape[1]
            return s
        res = evaluate(fn, te, sp, k, dev, desc=cond)
        gm = acc["g"] / acc["n"]
        rows.append({"condition": cond, "g_L": gm[0], "g_M": gm[1], "g_G": gm[2],
                     **{f"ndcg@{k}/{s}": res[f"ndcg@{k}/{s}"] for s in ["all"] + SEGS}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(cfg["paths"]["results"], f"gatecf_{run}.csv"), index=False)
    log("\n" + df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
