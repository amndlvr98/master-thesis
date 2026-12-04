"""Run variants x seeds sequentially. Finished runs are skipped; interrupted runs resume (run.py).
python -m src.train.sweep [--variants a b ...] [--seeds 1 2 3] [--tag t] [--set k=v ...] [--debug]"""
import argparse, os, subprocess, sys, time
from src.config import load_cfg
from src.log import log, setup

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
    setup("sweep", cfg)
    log(f"sweep: variants={a.variants} seeds={a.seeds or cfg['eval']['seeds']} profile={cfg['profile']}")
    done_emb = set()
    for v in a.variants:
        for s in a.seeds or cfg["eval"]["seeds"]:
            name = f"{v}{a.tag}_s{s}" + ("-debug" if a.debug else "")
            if os.path.exists(os.path.join(cfg["paths"]["results"], name + ".json")):
                log(f"skip {name} (already done)")
                continue
            cmd = [sys.executable, "-m", "src.train.run", "--config", a.config, "--variant", v, "--seed", str(s), "--tag", a.tag]
            cmd += (["--profile", a.profile] if a.profile else [])
            cmd += (["--debug"] if a.debug else []) + (["--set"] + a.set if a.set else [])
            if v.startswith("afhe") and v not in done_emb:  # make sure its sentence-transformer embeddings exist (skips if present)
                done_emb.add(v)
                subprocess.run([sys.executable, "-m", "src.data.embed", "--config", a.config, "--variants", v]
                               + (["--profile", a.profile] if a.profile else []) + (["--set"] + a.set if a.set else []), check=True)
            t0 = time.time()
            log(f">> start {name}: " + " ".join(cmd))
            subprocess.run(cmd, check=True)
            log(f"<< finished {name} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
