"""Run variants x seeds sequentially. Finished runs are skipped; interrupted runs resume (run.py).
python -m src.train.sweep [--variants a b ...] [--seeds 1 2 3] [--tag t] [--set k=v ...] [--debug]"""
import argparse, os, subprocess, sys
from src.config import load_cfg

DEF = ["sasrec", "mamba", "lightgcn", "afhe_LM_fixed", "afhe_LM_adaptive", "afhe_LMG_fixed", "afhe_LMG_adaptive"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile")
    ap.add_argument("--variants", nargs="*", default=DEF)
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--tag", default="")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a.profile)
    for v in a.variants:
        for s in a.seeds or cfg["eval"]["seeds"]:
            name = f"{v}{a.tag}_s{s}" + ("-debug" if a.debug else "")
            if os.path.exists(os.path.join(cfg["paths"]["results"], name + ".json")):
                print("skip", name)
                continue
            cmd = [sys.executable, "-m", "src.train.run", "--config", a.config, "--variant", v, "--seed", str(s), "--tag", a.tag]
            cmd += (["--profile", a.profile] if a.profile else [])
            cmd += (["--debug"] if a.debug else []) + (["--set"] + a.set if a.set else [])
            print(">>", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
