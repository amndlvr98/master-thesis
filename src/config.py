"""Configuration loading. ALL settings live in ONE file: configs/config.yaml
  Part A (stages 0-10, in pipeline order)  <  Part B profile(s)  <  Part C variant  <  --set key=value
Profile: --profile NAME[+NAME2] or env AFHE_PROFILE. Paths under /content/drive/MyDrive/afhe map to ./drive_afhe off Colab.
Inspect: python -m src.config [--profile P] [--variant V] [--set k=v]   |   python -m src.config --list"""
import os, yaml

CONFIG = "configs/config.yaml"
DRIVE = "/content/drive/MyDrive/afhe"
BASELINES = {"popularity", "content", "random"}  # no-training baselines (eval.full_rank --baseline), usable in report.pairs
STAGES = {"seed": "STAGE 0  run identity", "paths": "STAGE 1  paths", "hw": "STAGE 2  compute environment",
          "data": "STAGE 3  data and split protocol", "segments": "STAGE 4  item segments",
          "plm": "STAGE 5  semantic evidence (item text, sentence-transformer)", "model": "STAGE 6  model architecture",
          "train": "STAGE 7  training", "eval": "STAGE 8  evaluation", "experiments": "STAGE 9  experiment plan",
          "report": "STAGE 10 reporting and statistics", "profile": "(selected profile)", "_model": "(selected variant's model family)"}


def read_file(path=CONFIG):
    """-> (base settings, profiles, variants) from the single config file."""
    raw = yaml.safe_load(open(path, encoding="utf-8"))
    return raw, raw.pop("profiles", {}), raw.pop("variants", {})


def _set(cfg, key, val):
    *ps, last = key.split(".")
    d = cfg
    for p in ps:
        if p not in d:
            raise KeyError(f"unknown config option '{key}' (no section '{p}'); options are defined in {CONFIG}")
        d = d[p]
    if last not in d and not key.startswith("plm.max_chars."):
        raise KeyError(f"unknown config option '{key}' - check the spelling; options are defined in {CONFIG}")
    d[last] = val


def load_cfg(path=CONFIG, profile=None, variant=None, sets=()):
    cfg, profiles, variants = read_file(path)
    prof = profile or os.environ.get("AFHE_PROFILE")
    if prof:
        for name in prof.split("+"):
            if name not in profiles:
                raise KeyError(f"unknown profile '{name}'. Available: {sorted(profiles)}")
            for k, v in profiles[name].items():
                _set(cfg, k, v)
    cfg["profile"] = prof
    if variant:
        if variant not in variants:
            raise KeyError(f"unknown variant '{variant}'. Available: {sorted(variants)}")
        cfg["_model"] = variants[variant]["model"]
        for k, val in variants[variant].get("set", {}).items():
            _set(cfg, k, val)
    for s in sets:
        if "=" not in s:
            raise ValueError(f"--set expects key=value, got '{s}'")
        k, val = s.split("=", 1)
        _set(cfg, k, yaml.safe_load(val))
    if not os.path.exists("/content"):
        for k, v in cfg["paths"].items():
            if str(v).startswith(DRIVE):
                cfg["paths"][k] = str(v).replace(DRIVE, "drive_afhe", 1)
    validate(cfg, variants)
    return cfg


def add_args(ap):
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--profile", help="cpu | gtx950 | colab | quick | full (combine with +); see Part B of configs/config.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="section.option=value overrides")


def from_args(a):
    return load_cfg(a.config, a.profile, getattr(a, "variant", None), a.set)


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def validate(cfg, variants=None):
    """Fail early (with a clear message) on invalid option values, combinations or dangling references."""
    from src.data.text import FIELDS
    m, p, hw, d, t, e = cfg["model"], cfg["plm"], cfg["hw"], cfg["data"], cfg["train"], cfg["eval"]
    assert m["fusion"] in ("adaptive", "fixed", "equal"), f"model.fusion={m['fusion']!r}"
    assert m["use"] and set(m["use"]) <= {"L", "M", "G"}, f"model.use={m['use']!r} must be a subset of L,M,G"
    assert 0 <= m["collab_dropout"] < 1, "model.collab_dropout must be in [0,1)"
    bad = [f for f in p["text_fields"] if f not in FIELDS]
    assert p["text_fields"] and not bad, f"plm.text_fields invalid {bad}; allowed {FIELDS}"
    assert "default" in p["max_chars"], "plm.max_chars needs a 'default' entry"
    assert hw["device"] in ("auto", "cpu", "cuda"), f"hw.device={hw['device']!r}"
    assert hw["accum_steps"] >= 1 and t["batch_size"] >= 1 and d["max_seq_len"] >= 2
    assert 0 < d.get("user_sample_pct", 100) <= 100, "data.user_sample_pct must be in (0,100]"
    assert t["neg_mode"] in ("stratified", "uniform"), f"train.neg_mode={t['neg_mode']!r}"
    assert e["k"] >= 1 and e["n_neg_eval"] >= 1 and e["seeds"], "eval.k / n_neg_eval / seeds invalid"
    if variants:
        names = set(variants)
        for key in ("sweep_variants", "efficiency_variants"):
            bad = [v for v in cfg["experiments"][key] if v not in names]
            assert not bad, f"experiments.{key} names unknown variants {bad}; defined in Part C"
        bad = [v for pair in cfg["report"]["pairs"] for v in pair if v not in names | BASELINES]
        assert not bad, f"report.pairs names unknown variants {bad}"


def setup_hw(cfg):
    """Pick the device and apply hw.* options (threads, GPU memory cap). Returns 'cuda' or 'cpu'."""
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


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--variant")
    ap.add_argument("--list", action="store_true", help="list stages, profiles and variants")
    a = ap.parse_args()
    if a.list:
        _, profiles, variants = read_file(a.config)
        print("STAGES (pipeline order)")
        for k, t in STAGES.items():
            if not k.startswith("_") and k != "profile":
                print(f"  {k:12s} {t}")
        print("\nPROFILES  (--profile NAME[+NAME])")
        for n, pr in profiles.items():
            print(f"  {n:10s} {len(pr)} overrides")
        print("\nVARIANTS  (--variant NAME)")
        for n, v in variants.items():
            print(f"  {n:18s} model={v['model']:8s} " + ", ".join(f"{k}={x}" for k, x in v.get("set", {}).items()))
    else:
        cur = None
        for k, v in flat(from_args(a)).items():
            sec = k.split(".")[0]
            if sec != cur:
                cur = sec
                print(f"\n# {STAGES.get(sec, sec)}")
            print(f"{k} = {v}")
