"""List trained runs and where their files are. --find searches the WHOLE project for .pt files (e.g. checkpoints written under another
profile or folder). Debug runs end with -debug; every profile has its own checkpoint/results folder.
python -m src.eval.list_runs [--profile P] [--find]"""
import argparse, glob, json, os, time
from src.config import add_args, from_args


def mb(p):
    return f"{os.path.getsize(p) / 1e6:.1f} MB"


def when(p):
    return time.strftime("%m-%d %H:%M", time.localtime(os.path.getmtime(p)))


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--find", action="store_true", help="also list every .pt file anywhere in the project")
    a = ap.parse_args()
    cfg = from_args(a)
    ck, rd, k = cfg["paths"]["ckpt"], cfg["paths"]["results"], cfg["eval"]["k"]
    print(f"profile     : {cfg['profile']}\ncheckpoints : {os.path.abspath(ck)}\nresults     : {os.path.abspath(rd)}\n")
    runs = sorted(d for d in glob.glob(os.path.join(ck, "*")) if os.path.isdir(d))
    if not runs:
        print("no run folders in this checkpoint directory (other profiles use other folders; try --profile X or --find)")
    for d in runs:
        run = os.path.basename(d)
        files = [f"{n} {mb(os.path.join(d, n))} ({when(os.path.join(d, n))})" for n in ("best.pt", "last.pt", "model.pt") if os.path.exists(os.path.join(d, n))]
        res, status = os.path.join(rd, run + ".json"), "no result file yet (unfinished or stopped)"
        if os.path.exists(res):
            r = json.load(open(res))
            status = f"finished | best epoch {r.get('best_epoch')} | test ndcg@{k} {r.get('test', {}).get(f'ndcg@{k}/all', float('nan')):.4f}"
        print(f"{run:34s} {status}\n    files: {', '.join(files) or 'NONE'}")
    known = {os.path.basename(d) for d in runs}
    for j in sorted(glob.glob(os.path.join(rd, "*.json"))):
        run = os.path.basename(j)[:-5]
        if run not in known and not run.endswith("_full"):
            print(f"{run:34s} result file exists but NO checkpoint folder here (trained with another profile/path, or older code)")
    if a.find:
        print("\nAll .pt files under the project:")
        n = 0
        for root, dirs, files in os.walk("."):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for f in files:
                if f.endswith(".pt"):
                    p = os.path.join(root, f)
                    print(f"  {os.path.abspath(p)}  {mb(p)}  {when(p)}")
                    n += 1
        if not n:
            print("  none found: no model file exists anywhere in the project")


if __name__ == "__main__":
    main()
