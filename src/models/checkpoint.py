"""Self-describing model files: <ckpt>/<run>/model.pt = best weights + resolved config + metrics (written at the end of every training run).
  from src.models.checkpoint import load_trained;  model, cfg, sp, info = load_trained("mamba_s1", profile="cpu")   # or a path to a model.pt
  python -m src.models.checkpoint mamba_s1 --profile cpu        # check that a saved model loads and show what it is"""
import argparse, os, time
import torch
from src.config import add_args, load_cfg
from src.data.loaders import load_split
from src.models import build


def save_model(path, model, cfg, **info):
    b = {"format": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "config": cfg,
         "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **info}
    torch.save(b, path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic: never leaves a half-written file
    return path


def _load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # old torch without weights_only
        return torch.load(path, map_location=device)


def load_trained(spec, profile=None, device="cpu"):
    """spec = run name (looked up in the profile's checkpoint folder) or a path to model.pt -> (model in eval mode, config, split, info)."""
    path = spec if str(spec).endswith(".pt") else os.path.join(load_cfg(profile=profile)["paths"]["ckpt"], spec, "model.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. See what exists: python -m src.eval.list_runs [--profile P] --find")
    b = _load(path, device)
    cfg = b["config"]
    sp = load_split(cfg)
    model = build(b["model_family"], cfg, sp).to(device)
    model.load_state_dict(b["state_dict"])
    return model.eval(), cfg, sp, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("spec", help="run name (e.g. mamba_s1) or path to model.pt")
    a = ap.parse_args()
    model, cfg, sp, b = load_trained(a.spec, a.profile)
    t = b.get("test", {})
    print(f"OK: {b['run']} | family={b['model_family']} variant={b['variant']} seed={b['seed']} | best epoch {b['best_epoch']} | "
          f"{sum(p.numel() for p in model.parameters()):,} parameters | test ndcg@{cfg['eval']['k']} = {t.get(f'ndcg@{cfg['eval']['k']}/all', float('nan')):.4f} | saved {b['created']}")
