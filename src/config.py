"""Config loading. Precedence: default.yaml < profile(s) (configs/profiles.yaml) < variant (configs/ablations.yaml) < --set.
Profile: --profile NAME[+NAME2] or env AFHE_PROFILE. Paths under /content/drive/MyDrive/afhe map to ./drive_afhe off Colab."""
import os, yaml

DRIVE = "/content/drive/MyDrive/afhe"


def _set(cfg, key, val):
    *ps, last = key.split(".")
    d = cfg
    for p in ps:
        d = d[p]
    d[last] = val


def load_cfg(path="configs/default.yaml", profile=None, variant=None, sets=()):
    cfg = yaml.safe_load(open(path))
    base = os.path.dirname(path) or "."
    prof = profile or os.environ.get("AFHE_PROFILE")
    if prof:
        P = yaml.safe_load(open(os.path.join(base, "profiles.yaml")))
        for name in prof.split("+"):
            for k, v in P[name].items():
                _set(cfg, k, v)
    cfg["profile"] = prof
    if variant:
        v = yaml.safe_load(open(os.path.join(base, "ablations.yaml")))[variant]
        cfg["_model"] = v["model"]
        for k, val in v.get("set", {}).items():
            _set(cfg, k, val)
    for s in sets:
        k, val = s.split("=", 1)
        _set(cfg, k, yaml.safe_load(val))
    if not os.path.exists("/content"):
        for k, v in cfg["paths"].items():
            if str(v).startswith(DRIVE):
                cfg["paths"][k] = str(v).replace(DRIVE, "drive_afhe", 1)
    validate(cfg)
    return cfg


def add_args(ap):
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--profile", help="cpu | gtx950 | colab | full | quick (combine with +), see configs/profiles.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="key.sub=value overrides")


def from_args(a):
    return load_cfg(a.config, a.profile, getattr(a, "variant", None), a.set)


def setup_hw(cfg):
    """Pick device and apply hw.* options (threads, GPU memory cap). Returns 'cuda' or 'cpu'."""
    import torch
    from src.log import log
    hw, want, ok = cfg["hw"], cfg["hw"]["device"], torch.cuda.is_available()
    if want == "cuda" and not ok:
        log("WARNING: hw.device=cuda but CUDA is unavailable (CPU-only PyTorch build?) -> using cpu")
    dev = "cuda" if want in ("cuda", "auto") and ok else "cpu"
    if hw.get("threads"):
        torch.set_num_threads(hw["threads"])
    if dev == "cuda" and hw.get("gpu_mem_fraction"):
        torch.cuda.set_per_process_memory_fraction(hw["gpu_mem_fraction"])
    log(f"device={dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else f" threads={torch.get_num_threads()}"))
    return dev


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def validate(cfg):
    """Fail early on invalid option values/combinations."""
    from src.data.text import FIELDS
    m, p, hw, d, t = cfg["model"], cfg["plm"], cfg["hw"], cfg["data"], cfg["train"]
    assert m["fusion"] in ("adaptive", "fixed", "equal"), f"model.fusion={m['fusion']!r}"
    assert m["use"] and set(m["use"]) <= {"L", "M", "G"}, f"model.use={m['use']!r} must be a subset of L,M,G"
    assert 0 <= m["collab_dropout"] < 1, "model.collab_dropout must be in [0,1)"
    bad = [f for f in p["text_fields"] if f not in FIELDS]
    assert p["text_fields"] and not bad, f"plm.text_fields invalid {bad}; allowed {FIELDS}"
    assert "default" in p["max_chars"], "plm.max_chars needs a 'default' entry"
    assert hw["device"] in ("auto", "cpu", "cuda"), f"hw.device={hw['device']!r}"
    assert hw["accum_steps"] >= 1 and t["batch_size"] >= 1 and d["max_seq_len"] >= 2
    assert 0 < d.get("user_sample_pct", 100) <= 100, "data.user_sample_pct must be in (0,100]"


if __name__ == "__main__":  # python -m src.config [--profile P] [--variant V] [--set k=v ...]  -> print the resolved configuration
    import argparse
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--variant")
    a = ap.parse_args()
    for k, v in sorted(flat(from_args(a)).items()):
        print(f"{k} = {v}")
