"""Aggregate results/*.json (non-debug) and run significance tests.
python -m src.eval.report                       -> mean±std over seeds, results/summary.csv + summary.tex
python -m src.eval.report --compare A B         -> per-seed, per-segment tests of B vs A on per-user NDCG@k
(Mann-Whitney U as in the proposal + paired Wilcoxon; eval candidates are per-seed, so tests are within-seed.)"""
import argparse, glob, json, os
import numpy as np, pandas as pd, yaml
from scipy.stats import mannwhitneyu, wilcoxon
from src.data.segments import SEGS


def load(rd):
    out = []
    for f in glob.glob(os.path.join(rd, "*.json")):
        r = json.load(open(f))
        if "test" in r and not r.get("debug"):
            t = r["test"]
            r["flat"] = {**t, "tail_share": sum(t[f"rec_share/{s}"] for s in ("tail", "few", "cold")),
                         "sec_per_epoch": r.get("sec_per_epoch")}
            out.append(r)
    return out


def summary(rd, k):
    rows = load(rd)
    cols = [f"ndcg@{k}/{s}" for s in ["all"] + SEGS] + [f"hr@{k}/all", f"arp@{k}", f"coverage@{k}", "tail_share", "sec_per_epoch"]
    df = pd.DataFrame([{"variant": r["model"], **{c: r["flat"].get(c) for c in cols}} for r in rows])
    g = df.groupby("variant")
    mean, std, n = g[cols].mean(), g[cols].std().fillna(0), g.size()
    mean.insert(0, "seeds", n)
    mean.to_csv(os.path.join(rd, "summary.csv"))
    std.to_csv(os.path.join(rd, "summary_std.csv"))
    with open(os.path.join(rd, "summary.tex"), "w") as f:
        f.write(" & ".join(["variant"] + [c.replace("_", r"\_") for c in cols]) + r" \\" + "\n")
        for v in mean.index:
            f.write(v.replace("_", r"\_") + " & " + " & ".join(f"{mean.loc[v, c]:.4f}$\\pm${std.loc[v, c]:.4f}" for c in cols) + r" \\" + "\n")
    print(mean.round(4).T.to_string())


def compare(rd, a, b, k):
    nd = lambda z: np.where(z["rank"] < k, 1 / np.log2(z["rank"] + 2), 0.0)
    rows = []
    for fa in sorted(glob.glob(os.path.join(rd, f"{a}_s*_test.npz"))):
        fb = fa.replace(f"{a}_s", f"{b}_s")
        if not os.path.exists(fb) or "-debug" in fa:
            continue
        A, B = np.load(fa), np.load(fb)
        x_all, y_all = nd(A), nd(B)
        for name, m in [("all", np.ones(len(x_all), bool))] + [(s, A["seg"] == j) for j, s in enumerate(SEGS)]:
            x, y = x_all[m], y_all[m]
            if len(x) < 2:
                continue
            try:
                pm = mannwhitneyu(x, y).pvalue
            except ValueError:
                pm = np.nan
            try:
                pw = wilcoxon(x, y).pvalue
            except ValueError:
                pw = np.nan
            rows.append({"seed": os.path.basename(fa).split("_s")[-1].split("_")[0], "segment": name, "n": len(x),
                         f"{a}": x.mean(), f"{b}": y.mean(), "rel_gain_%": 100 * (y.mean() - x.mean()) / max(x.mean(), 1e-12),
                         "p_mwu": pm, "p_wilcoxon": pw})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rd, f"compare_{a}_vs_{b}.csv"), index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    rd, k = cfg["paths"]["results"], cfg["eval"]["k"]
    compare(rd, *a.compare, k) if a.compare else summary(rd, k)
