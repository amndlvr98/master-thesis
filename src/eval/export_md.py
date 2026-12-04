"""Results -> thesis: CSV/PNG in <results> -> thesis/generated/*.md + thesis/figures; --build assembles thesis/thesis_full.md
(replaces <!-- include: generated/x.md --> markers; markers without a file stay visible as placeholders).
python -m src.eval.export_md [--profile P] [--build]"""
import argparse, glob, os, re, shutil
import pandas as pd
from src.config import add_args, from_args
from src.log import log, setup

T = "thesis"


def md(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows) + "\n"


def write(name, df):
    open(os.path.join(T, "generated", name + ".md"), "w", encoding="utf-8").write(md(df))
    log(f"  wrote generated/{name}.md")


def export(rd):
    os.makedirs(os.path.join(T, "generated"), exist_ok=True)
    os.makedirs(os.path.join(T, "figures"), exist_ok=True)
    for sfx in ("", "_full"):
        f, g = os.path.join(rd, f"summary{sfx}.csv"), os.path.join(rd, f"summary_std{sfx}.csv")
        if os.path.exists(f) and os.path.exists(g):
            m, s = pd.read_csv(f, index_col=0), pd.read_csv(g, index_col=0)
            t = pd.DataFrame(index=m.index)
            t["seeds"] = m["seeds"].astype(int)
            for c in m.columns:
                if c != "seeds":
                    t[c] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(m[c], s[c])]
            write(f"summary{sfx}", t.reset_index())
        f = os.path.join(rd, f"ci{sfx}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            d["txt"] = [f"{a:.4f} [{b:.4f}, {c:.4f}]" for a, b, c in zip(d.ndcg, d.ci_lo, d.ci_hi)]
            write(f"ci{sfx}", d.pivot(index="variant", columns="segment", values="txt").reset_index())
    for pat in ("efficiency.csv", "ablation_matrix*.csv", "tradeoff*.csv", "gate_*.csv", "gatecf_*.csv", "cidiff_*.csv", "compare_*.csv"):
        for f in sorted(glob.glob(os.path.join(rd, pat))):
            write(os.path.splitext(os.path.basename(f))[0], pd.read_csv(f))
    for p in glob.glob(os.path.join(rd, "*.png")):
        shutil.copy(p, os.path.join(T, "figures"))


def build():
    def inc(m):
        p = os.path.join(T, m.group(1))
        return open(p, encoding="utf-8").read() if os.path.exists(p) else m.group(0)
    parts = [re.sub(r"<!-- include: (\S+) -->", inc, open(f, encoding="utf-8").read()) for f in sorted(glob.glob(os.path.join(T, "0*.md")))]
    open(os.path.join(T, "thesis_full.md"), "w", encoding="utf-8").write("\n\n".join(parts))
    log(f"built {T}/thesis_full.md ({len(parts)} chapters)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    cfg = from_args(a)
    setup("export_md", cfg)
    export(cfg["paths"]["results"])
    if a.build:
        build()
