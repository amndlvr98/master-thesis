"""One-stop results report: runs all aggregations and writes <results>/REPORT.md (structured, reproducible).
python -m src.eval.final_report [--profile P]"""
import argparse, contextlib, glob, io, os, time
import pandas as pd
from src.config import add_args, from_args
from src.data.segments import SEGS
from src.eval import report as R
from src.eval.export_md import md
from src.log import log, setup, step


def quiet(fn, *a):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return fn(*a)
    except Exception as e:
        log(f"  skipped {fn.__name__}: {type(e).__name__}: {e}")


def mean_std(rd, sfx):
    f, g = os.path.join(rd, f"summary{sfx}.csv"), os.path.join(rd, f"summary_std{sfx}.csv")
    if not (os.path.exists(f) and os.path.exists(g)):
        return None
    m, s = pd.read_csv(f, index_col=0), pd.read_csv(g, index_col=0)
    t = pd.DataFrame(index=m.index)
    t["seeds"] = m["seeds"].astype(int)
    for c in m.columns:
        if c != "seeds":
            t[c] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(m[c], s[c])]
    return t


def csv_md(path):
    return md(pd.read_csv(path)) if os.path.exists(path) else "_not available (run the corresponding step)_\n"


def mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else float("nan")


def results_tables(t):
    acc = [c for c in t.columns if c.startswith(("ndcg@", "hr@", "mrr@"))]
    vis = [c for c in t.columns if c.startswith(("arp@", "coverage@", "gini@")) or c == "tail_share"]
    return ("**Accuracy** (NDCG / HR / MRR overall and per target segment)\n\n" + md(t[["seeds"] + acc].reset_index()) +
            "\n**Visibility and cost** (ARP = average popularity of recommended items, Gini = exposure inequality, tail_share = share of tail/few/cold items in top-K)\n\n"
            + md(t[vis + [c for c in ["sec_per_epoch"] if c in t.columns]].reset_index()))


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    cfg = from_args(a)
    setup("final_report", cfg)
    rd, k, rc = cfg["paths"]["results"], cfg["eval"]["k"], cfg["report"]
    has_full = bool(glob.glob(os.path.join(rd, "*_full.json")))
    with step("aggregate results"):
        for full in ([False, True] if has_full else [False]):
            quiet(R.summary, rd, k, full)
            quiet(R.ci_table, rd, k, full, rc["n_boot"])
            quiet(R.matrix, rd, k, full)
            quiet(R.tradeoff, rd, k, full)
        quiet(R.curves, rd)
        for A, B in rc["pairs"]:
            quiet(R.ci_diff, rd, A, B, k, False, rc["margin"])
            quiet(R.compare, rd, A, B, k, False)
    rows = R.load(rd)
    S = [f"# Results report\nProfile: `{cfg['profile']}` | results dir: `{rd}` | generated {time.strftime('%Y-%m-%d %H:%M')} | runs: {len(rows)}\n"]
    # 1 inventory
    inv = {}
    for r in rows:
        m = r.get("manifest") or {}
        d = inv.setdefault(r["model"], {"seeds": [], "best_epoch": [], "sec_epoch": [], "params": m.get("params"), "git": set(), "device": m.get("gpu") or "cpu", "hash": m.get("config_hash")})
        d["seeds"].append(r["seed"]), d["best_epoch"].append(r.get("best_epoch")), d["sec_epoch"].append(r.get("sec_per_epoch"))
        d["git"].add(f"{m.get('git_commit')}{'*' if m.get('git_dirty') else ''}")
    df = pd.DataFrame([{"variant": v, "seeds": ",".join(map(str, sorted(d["seeds"]))), "best_epoch(mean)": mean(d["best_epoch"]), "sec/epoch": mean(d["sec_epoch"]),
                        "params": d["params"], "commit (*=dirty)": ",".join(sorted(d["git"])), "device": d["device"], "config_hash": d["hash"]} for v, d in sorted(inv.items())])
    S.append("## 1. Run inventory\n\n" + (md(df) if len(df) else "_no runs found_\n"))
    # 2 data + embedding
    man = next((r["manifest"] for r in rows if r.get("manifest") and r["manifest"].get("data")), None)
    if man:
        dd = man["data"]
        S.append("## 2. Data and item text\n\n" + ", ".join(f"{x}: {dd[x]:,}" for x in ("users", "items", "train_users", "train_interactions", "val", "test", "cold_items_heldout")) + "\n\n" +
                 md(pd.DataFrame({"segment": SEGS, "items": [dd["items_per_segment"][s] for s in SEGS], "test_targets": [dd["test_targets_per_segment"][s] for s in SEGS]})) +
                 f"\nSegments by training count: {cfg['segments']} (cold = unseen in training).\n")
        e = man.get("embedding")
        if e:
            S.append("**Sentence-transformer / item text (default settings)**\n\n" + md(pd.DataFrame([{k_: str(v) for k_, v in e.items() if k_ not in ("examples", "max_chars")}])) + f"\nExample text: `{e['examples'][0]}`\n")
    # 3 main
    t = mean_std(rd, "")
    S.append("## 3. Main results (sampled evaluation: target vs sampled negatives, mean ± std over seeds)\n\n" + (results_tables(t) if t is not None else "_not available_\n"))
    tf = mean_std(rd, "_full")
    if tf is not None:
        S.append("## 4. Full-catalog ranking (fixed test-user subset)\n\n" + results_tables(tf))
    S.append("## 5. Ablation matrix (only options that differ between variants are shown)\n\n" + csv_md(os.path.join(rd, "ablation_matrix.csv")))
    ci = os.path.join(rd, "ci.csv")
    if os.path.exists(ci):
        d = pd.read_csv(ci)
        d["txt"] = [f"{x:.4f} [{y:.4f}, {z:.4f}]" for x, y, z in zip(d.ndcg, d.ci_lo, d.ci_hi)]
        S.append("## 6. NDCG with 95% bootstrap CI (users resampled, seeds averaged)\n\n" + md(d.pivot(index="variant", columns="segment", values="txt").reset_index()))
    pc = ""
    for A, B in rc["pairs"]:
        p = os.path.join(rd, f"cidiff_{A}_vs_{B}.csv")
        if os.path.exists(p):
            pc += f"**{B} − {A}** (paired bootstrap, non-inferiority margin {rc['margin']})\n\n" + csv_md(p) + "\n"
    S.append("## 7. Pairwise comparisons\n\n" + (pc or "_not available_\n"))
    gt = ""
    for p in sorted(glob.glob(os.path.join(rd, "gate*_*.csv"))):
        gt += f"**{os.path.basename(p)}**\n\n" + csv_md(p) + "\n"
        png = p[:-4] + ".png"
        if os.path.exists(png):
            gt += f"![]({os.path.basename(png)})\n\n"
    S.append("## 8. Gate analysis\n\n" + (gt or "_run src.eval.gate_analysis / gate_counterfactual_\n"))
    figs = "".join(f"![{n}]({n}.png)\n\n" for n in ("tradeoff", "curves") if os.path.exists(os.path.join(rd, n + ".png")))
    S.append("## 9. Accuracy vs visibility, learning curves\n\n" + (figs or "_not available_\n"))
    S.append("## 10. Efficiency\n\n" + csv_md(os.path.join(rd, "efficiency.csv")))
    if man:
        cf = {kk: v for kk, v in man["config_flat"].items() if not kk.startswith("paths.")}
        S.append("## 11. Reproducibility\n\nCommit `" + str(man["git_commit"]) + "`, torch " + str(man["torch"]) + ", python " + str(man["python"]) + ", " + str(man["os"]) +
                 ".\nResolved config of the first run (per-run manifests: `manifests/`; print any config: `python -m src.config --profile <P> --variant <V>`):\n\n```\n" +
                 "\n".join(f"{kk} = {v}" for kk, v in sorted(cf.items())) + "\n```\n")
    out = os.path.join(rd, "REPORT.md")
    open(out, "w", encoding="utf-8").write("\n".join(S))
    log(f"DONE wrote {out}")


if __name__ == "__main__":
    main()
