"""Aggregate results/*.json (non-debug) and run significance tests.
python -m src.eval.report                       -> mean±std over seeds, results/summary.csv + summary.tex
python -m src.eval.report --compare A B         -> per-seed, per-segment tests of B vs A on per-user NDCG@k
(Mann-Whitney U as in the proposal + paired Wilcoxon; eval candidates are per-seed, so tests are within-seed.)"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd, yaml
from scipy.stats import mannwhitneyu, wilcoxon
from src.config import add_args, from_args
from src.data.segments import SEGS


def load(rd, full=False):
    out = []
    for f in glob.glob(os.path.join(rd, "*.json")):
        if f.endswith("_full.json") != full:
            continue
        r = json.load(open(f))
        if "test" in r and not r.get("debug"):
            t = r["test"]
            r["flat"] = {**t, "tail_share": sum(t[f"rec_share/{s}"] for s in ("tail", "few", "cold")),
                         "sec_per_epoch": r.get("sec_per_epoch")}
            out.append(r)
    return out


def summary(rd, k, full=False):
    rows = load(rd, full)
    sfx = "_full" if full else ""
    cols = [f"ndcg@{k}/{s}" for s in ["all"] + SEGS] + [f"hr@{k}/all", f"mrr@{k}/all", f"arp@{k}", f"coverage@{k}", f"gini@{k}", "tail_share", "sec_per_epoch"]
    df = pd.DataFrame([{"variant": r["model"], **{c: r["flat"].get(c) for c in cols}} for r in rows])
    g = df.groupby("variant")
    mean, std, n = g[cols].mean(), g[cols].std().fillna(0), g.size()
    mean.insert(0, "seeds", n)
    mean.to_csv(os.path.join(rd, f"summary{sfx}.csv"))
    std.to_csv(os.path.join(rd, f"summary_std{sfx}.csv"))
    with open(os.path.join(rd, f"summary{sfx}.tex"), "w") as f:
        f.write(" & ".join(["variant"] + [c.replace("_", r"\_") for c in cols]) + r" \\" + "\n")
        for v in mean.index:
            f.write(v.replace("_", r"\_") + " & " + " & ".join(f"{mean.loc[v, c]:.4f}$\\pm${std.loc[v, c]:.4f}" for c in cols) + r" \\" + "\n")
    print(mean.round(4).T.to_string())


def compare(rd, a, b, k, full=False):
    nd = lambda z: np.where(z["rank"] < k, 1 / np.log2(z["rank"] + 2), 0.0)
    rows = []
    sfx = "_fullrank.npz" if full else "_test.npz"
    for fa in sorted(glob.glob(os.path.join(rd, f"{a}_s*{sfx}"))):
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


def _variants(rd, full):
    sfx = "_fullrank.npz" if full else "_test.npz"
    return sorted({re.sub(r"_s\d+" + re.escape(sfx) + "$", "", os.path.basename(f))
                   for f in glob.glob(os.path.join(rd, "*" + sfx)) if "-debug" not in f})


def _users(rd, v, k, full):
    """Per-user NDCG@k averaged over seeds (same users in every seed) + target segments."""
    sfx = "_fullrank.npz" if full else "_test.npz"
    fs = [f for f in sorted(glob.glob(os.path.join(rd, f"{v}_s*{sfx}"))) if "-debug" not in f]
    Z = [np.load(f) for f in fs]
    n = min(len(z["rank"]) for z in Z)
    return np.mean([np.where(z["rank"][:n] < k, 1 / np.log2(z["rank"][:n] + 2), 0.0) for z in Z], 0), Z[0]["seg"][:n]


def _groups(seg):
    return [("all", np.ones(len(seg), bool))] + [(s, seg == j) for j, s in enumerate(SEGS)]


def ci_table(rd, k, full=False, n_boot=1000):
    """Mean per-user NDCG@k with 95% bootstrap CI (resampling users) per variant and segment."""
    rng, rows = np.random.default_rng(0), []
    for v in _variants(rd, full):
        nd, seg = _users(rd, v, k, full)
        for name, m in _groups(seg):
            x = nd[m]
            if len(x) < 2:
                continue
            bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
            rows.append({"variant": v, "segment": name, "n": len(x), "ndcg": x.mean(),
                         "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rd, "ci" + ("_full" if full else "") + ".csv"), index=False)
    df["txt"] = df.apply(lambda r: f"{r.ndcg:.4f} [{r.ci_lo:.4f},{r.ci_hi:.4f}]", axis=1)
    print(df.pivot(index="variant", columns="segment", values="txt").to_string())


def ci_diff(rd, a, b, k, full=False, margin=0.005, n_boot=2000):
    """Paired bootstrap of per-user NDCG@k difference (B - A). noninferior = CI lower bound > -margin (H5)."""
    xa, sa = _users(rd, a, k, full)
    xb, _ = _users(rd, b, k, full)
    n = min(len(xa), len(xb))
    d, seg, rng, rows = (xb[:n] - xa[:n]), sa[:n], np.random.default_rng(0), []
    for name, m in _groups(seg):
        x = d[m]
        if len(x) < 2:
            continue
        bs = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
        lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
        rows.append({"segment": name, "n": len(x), "mean_diff": x.mean(), "ci_lo": lo, "ci_hi": hi,
                     "verdict": "B better" if lo > 0 else ("B worse" if hi < 0 else "no sig. difference"),
                     f"noninferior(margin={margin})": bool(lo > -margin)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rd, f"cidiff_{a}_vs_{b}" + ("_full" if full else "") + ".csv"), index=False)
    print(df.round(4).to_string(index=False))


def tradeoff(rd, k, full=False):
    """Accuracy (overall NDCG@k) vs visibility (share of tail/few/cold items in top-k) per variant -> PNG + CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.DataFrame([{"variant": r["model"], "ndcg": r["flat"][f"ndcg@{k}/all"], "tail_share": r["flat"]["tail_share"]}
                       for r in load(rd, full)]).groupby("variant").mean()
    sfx = "_full" if full else ""
    df.to_csv(os.path.join(rd, f"tradeoff{sfx}.csv"))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df.tail_share, df.ndcg)
    for v, r in df.iterrows():
        ax.annotate(v, (r.tail_share, r.ndcg), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel(f"share of tail/few-shot/cold items in top-{k}")
    ax.set_ylabel(f"NDCG@{k} (all)")
    fig.tight_layout()
    fig.savefig(os.path.join(rd, f"tradeoff{sfx}.png"), dpi=200)
    print(df.round(4).to_string())


def matrix(rd, k, full=False):
    """Ablation matrix: per variant the config options that DIFFER across variants + key metrics (uses manifests in result JSONs)."""
    by = {}
    for r in load(rd, full):
        by.setdefault(r["model"], []).append(r)
    cf = {v: {kk: str(vv) for kk, vv in rs[0]["manifest"]["config_flat"].items() if not kk.startswith("paths.") and kk not in ("seed", "profile")}
          for v, rs in by.items() if rs[0].get("manifest")}
    vary = [kk for kk in sorted({x for c in cf.values() for x in c}) if len({c.get(kk) for c in cf.values()}) > 1]
    cols = [f"ndcg@{k}/{s}" for s in ["all"] + SEGS] + [f"mrr@{k}/all", f"gini@{k}", "tail_share"]
    rows = []
    for v, c in cf.items():
        fl = pd.DataFrame([r["flat"] for r in by[v]])
        rows.append({"variant": v, "seeds": len(by[v]), **{kk: c.get(kk, "-") for kk in vary},
                     **{m: (fl[m].mean() if m in fl else float("nan")) for m in cols}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rd, "ablation_matrix" + ("_full" if full else "") + ".csv"), index=False)
    print(df.round(4).to_string(index=False))


def curves(rd):
    """Validation NDCG@k per epoch for each variant (lowest seed) -> curves.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    best = {}
    for r in load(rd):
        if r.get("history") and (r["model"] not in best or r["seed"] < best[r["model"]]["seed"]):
            best[r["model"]] = r
    fig, ax = plt.subplots(figsize=(6, 4))
    for v, r in sorted(best.items()):
        pts = [(h["epoch"], h["val_ndcg"]) for h in r["history"] if h["val_ndcg"] is not None]
        ax.plot(*zip(*pts), label=v)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation NDCG@10 (all)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(rd, "curves.png"), dpi=200)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))   # per-seed MWU/Wilcoxon tests
    ap.add_argument("--ci", action="store_true")                # bootstrap CIs per variant/segment
    ap.add_argument("--ci-diff", nargs=2, metavar=("A", "B"))   # paired bootstrap B-A, non-inferiority
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--tradeoff", action="store_true")          # accuracy vs visibility plot
    ap.add_argument("--matrix", action="store_true")            # ablation matrix (differing config + metrics)
    ap.add_argument("--curves", action="store_true")            # validation learning curves
    ap.add_argument("--full", action="store_true")              # use full-ranking results (src.eval.full_rank)
    a = ap.parse_args()
    cfg = from_args(a)
    rd, k = cfg["paths"]["results"], cfg["eval"]["k"]
    if a.compare:
        compare(rd, *a.compare, k, a.full)
    elif a.ci_diff:
        ci_diff(rd, *a.ci_diff, k, a.full, a.margin)
    elif a.ci:
        ci_table(rd, k, a.full)
    elif a.tradeoff:
        tradeoff(rd, k, a.full)
    elif a.matrix:
        matrix(rd, k, a.full)
    elif a.curves:
        curves(rd)
    else:
        summary(rd, k, a.full)
