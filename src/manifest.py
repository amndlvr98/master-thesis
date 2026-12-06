"""Run manifest: resolved config + hash, git commit, environment, data/segment stats, embedding info
-> <results>/manifests/<run>.json (also embedded in result JSONs, used by the ablation matrix and REPORT.md)."""
import hashlib, json, os, platform, subprocess, time
import numpy as np
from src.config import flat
from src.data.segments import SEGS
from src.data.text import emb_info
from src.log import log


def _git(*a):
    try:
        return subprocess.check_output(["git", *a], stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except Exception:
        return None


def data_id(sp):
    """Short fingerprint of the processed data; detects checkpoints/embeddings that were made for different data."""
    return hashlib.sha1(np.asarray(sp["counts"]).tobytes() + f"{sp['n_users']}-{sp['n_items']}".encode()).hexdigest()[:8]


def collect(cfg, sp=None, run=None, extra=None):
    import torch
    cuda = torch.cuda.is_available()
    skip = {"paths", "seed"}
    h = hashlib.sha1(json.dumps({k: v for k, v in cfg.items() if k not in skip}, sort_keys=True, default=str).encode()).hexdigest()[:8]
    m = {"run": run, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config_hash": h,
         "git_commit": _git("rev-parse", "--short", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
         "python": platform.python_version(), "torch": torch.__version__, "os": platform.platform(),
         "cuda": torch.version.cuda if cuda else None, "gpu": torch.cuda.get_device_name(0) if cuda else None,
         "cpu_threads": torch.get_num_threads(), "config": cfg, "config_flat": flat(cfg)}
    if sp is not None:
        seg, tseg = sp["seg"], np.array([sp["seg"][t] for _, _, t in sp["test"]])
        m["data"] = {"users": sp["n_users"], "items": sp["n_items"], "train_users": len(sp["train"]),
                     "train_interactions": int(sp["counts"].sum()), "val": len(sp["val"]), "test": len(sp["test"]),
                     "cold_items_heldout": len(sp["cold_items"]),
                     "items_per_segment": {n: int((seg[1:] == j).sum()) for j, n in enumerate(SEGS)},
                     "test_targets_per_segment": {n: int((tseg == j).sum()) for j, n in enumerate(SEGS)}}
    m["embedding"] = emb_info(cfg)
    if sp is not None:
        m["data_id"] = data_id(sp)
    m.update(extra or {})
    return m


def save_manifest(cfg, m):
    d = os.path.join(cfg["paths"]["results"], "manifests")
    os.makedirs(d, exist_ok=True)
    json.dump(m, open(os.path.join(d, f"{m['run']}.json"), "w", encoding="utf-8"), indent=1, default=str)


def log_manifest(cfg, m):
    log(f"manifest: commit={m['git_commit']}{'*' if m['git_dirty'] else ''} config_hash={m['config_hash']} torch={m['torch']} "
        f"cuda={m['cuda']} gpu={m['gpu']} threads={m['cpu_threads']}")
    if m.get("data"):
        log("data: " + ", ".join(f"{k}={v}" for k, v in m["data"].items()))
    e = m.get("embedding")
    if e:
        log(f"embedding: {e['model']} dim={e['dim']} fields={e['text_fields']} mean_tokens={e['mean_tokens']:.0f} truncated={e['truncated_pct']:.1f}%")
    log("config:\n" + "\n".join(f"  {k} = {v}" for k, v in sorted(m["config_flat"].items())))
