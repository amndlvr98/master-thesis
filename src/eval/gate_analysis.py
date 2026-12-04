"""Mean gate weights (g_L, g_M, g_G) + entropy per CANDIDATE-item segment on the test set (H4/H6, RQ5).
python -m src.eval.gate_analysis [--variant afhe_LMG_adaptive] [--seed 1] [--tag t]
Out: results/gate_<run>.csv and .png (needs the trained best.pt of that run)."""
import argparse, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, torch, yaml
from src.data.loaders import get_loaders
from src.data.segments import SEGS
from src.models import build
from src.train.run import ckpt_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", default="afhe_LMG_adaptive")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    v = yaml.safe_load(open("configs/ablations.yaml"))[a.variant]
    for key, val in v.get("set", {}).items():
        *ps, last = key.split(".")
        d = cfg
        for p in ps:
            d = d[p]
        d[last] = val
    assert cfg["model"]["fusion"] == "adaptive", "gate analysis needs an adaptive variant"
    cfg["seed"] = a.seed or cfg["eval"]["seeds"][0]
    run = f"{a.variant}{a.tag}_s{cfg['seed']}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sp, _, _, te = get_loaders(cfg)
    model = build(v["model"], cfg, sp).to(dev)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir(cfg, run), "best.pt"), map_location=dev))
    model.eval()
    S, S2, H, N = (np.zeros((5, 3)), np.zeros((5, 3)), np.zeros(5), np.zeros(5))
    with torch.no_grad():
        for b in te:
            b = {x: t.to(dev) for x, t in b.items()}
            g = model.fuse(b)[1].cpu().numpy()                      # [B, C, 3]
            seg = sp["seg"][b["cand"].cpu().numpy()]                # [B, C]
            for j in range(5):
                m = seg == j
                if m.any():
                    gj = g[m]
                    S[j] += gj.sum(0)
                    S2[j] += (gj ** 2).sum(0)
                    H[j] += -(gj * np.log(gj + 1e-12)).sum()
                    N[j] += len(gj)
    mean = S / np.maximum(N, 1)[:, None]
    std = np.sqrt(np.maximum(S2 / np.maximum(N, 1)[:, None] - mean ** 2, 0))
    df = pd.DataFrame({"segment": SEGS, "n_cand": N.astype(int), "g_L": mean[:, 0], "g_M": mean[:, 1], "g_G": mean[:, 2],
                       "std_L": std[:, 0], "std_M": std[:, 1], "std_G": std[:, 2], "entropy": H / np.maximum(N, 1)})
    out = cfg["paths"]["results"]
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"gate_{run}.csv"), index=False)
    print(df.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bottom = np.zeros(5)
    for i, (lab, col) in enumerate((("g_L semantic", "#4C78A8"), ("g_M sequential", "#F58518"), ("g_G collaborative", "#54A24B"))):
        ax.bar(SEGS, mean[:, i], bottom=bottom, label=lab, color=col)
        bottom += mean[:, i]
    ax.set_ylabel("mean gate weight")
    ax.set_xlabel("candidate item segment")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"gate_{run}.png"), dpi=200)


if __name__ == "__main__":
    main()
