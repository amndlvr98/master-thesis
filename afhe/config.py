"""Single configuration file -> resolved, validated Cfg.   configs/config.yaml < --profile < variant < --set section.option=value
Part A of the file = stage settings, Part B = profiles, Part C = variants (baselines and ablations A0-A13)."""
import copy, hashlib, json, os
import yaml
from .constants import COLLABORATIVE, SEMANTIC, SEQUENTIAL

CONFIG_PATH = "configs/config.yaml"
TEXT_FIELDS = ("title", "brand", "categories", "description")  # thesis 6.5: no review- or behaviour-derived fields
FAMILIES = ("popularity", "knn", "prior", "seq", "lightgcn", "concat", "coldgen", "tailctx", "unisrec", "proto", "afhe", "acc")


class Cfg(dict):
    """dict with attribute access: cfg.data.kcore"""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)


def _wrap(x):
    if isinstance(x, dict):
        return Cfg({k: _wrap(v) for k, v in x.items()})
    return [_wrap(v) for v in x] if isinstance(x, list) else x


def _set(cfg, key, val):
    *parents, last = key.split(".")
    d = cfg
    for p in parents:
        if p not in d:
            raise KeyError(f"unknown option '{key}' (no section '{p}')")
        d = d[p]
    if last not in d:
        raise KeyError(f"unknown option '{key}': check the spelling (all options are defined in {CONFIG_PATH})")
    d[last] = val


def read(path=CONFIG_PATH):
    """-> (base settings, profiles, presets, variants) exactly as written in the file."""
    raw = yaml.safe_load(open(path, encoding="utf-8"))
    return raw, raw.pop("profiles", {}), raw.pop("presets", {}), raw.pop("variants", {})


def _apply_variant(cfg, name, v, presets):
    """Options of a variant = its presets (`use`, in order) overridden by its own `set`; every option it names is pinned."""
    cfg["variant"], cfg["family"] = name, v["family"]
    unknown = [p for p in v.get("use", []) if p not in presets]
    if unknown:
        raise KeyError(f"variant '{name}' uses unknown presets {unknown}. Available: {sorted(presets)}")
    options = {}
    for preset in v.get("use", []):
        options.update(presets[preset])
    options.update(v.get("set", {}))
    for k, val in options.items():
        _set(cfg, k, val)
        cfg["pinned"].append(k)  # pinned options are never overridden by tuned hyper-parameters


def load(path=CONFIG_PATH, profile=None, variant=None, sets=()):
    cfg, profiles, presets, variants = read(path)
    prof = profile or os.environ.get("AFHE_PROFILE") or ""
    for name in filter(None, prof.split("+")):
        if name not in profiles:
            raise KeyError(f"unknown profile '{name}'. Available: {sorted(profiles)}")
        for k, v in profiles[name].items():
            _set(cfg, k, v)
    cfg["profile"], cfg["variant"], cfg["family"], cfg["pinned"] = prof or "default", None, "afhe", []
    base = copy.deepcopy(cfg)
    if variant:
        if variant not in variants:
            raise KeyError(f"unknown variant '{variant}'. Available: {sorted(variants)}")
        _apply_variant(cfg, variant, variants[variant], presets)
    for s in sets:
        if "=" not in s:
            raise ValueError(f"--set expects key=value, got '{s}'")
        k, val = s.split("=", 1)
        _set(cfg, k, yaml.safe_load(val))
        cfg["pinned"].append(k)
    cfg = _wrap(cfg)
    validate(cfg)
    listed = {"train.variants": cfg.train.variants, "tune.models": cfg.tune.models, "analysis.ablations": cfg.analysis.ablations,
              "stats.best_baseline_from": cfg.stats.best_baseline_from, "tiers.core": cfg.tiers.core, "analysis.acc_ablations": cfg.analysis.acc_ablations,
              "stats.tournament_models": cfg.stats.tournament_models}
    for where, names in listed.items():
        assert all(n in variants for n in names), f"{where} names unknown variants: {[n for n in names if n not in variants]}"
    for name, v in variants.items():  # every variant must be valid, so typos surface immediately
        c = copy.deepcopy(base)
        _apply_variant(c, name, v, presets)
        validate(_wrap(c))
    return cfg


def from_json(blob):
    return _wrap(json.loads(blob))


def clone(cfg):
    return from_json(json.dumps(cfg))


def validate(cfg):
    d, p, e, m, t = cfg.data, cfg.protocol, cfg.embed, cfg.model, cfg.train
    assert cfg.family in FAMILIES, f"family={cfg.family!r}; allowed {FAMILIES}"
    assert d.kcore >= 1 and 0 < d.user_sample_pct <= 100, "data.kcore >= 1 and 0 < data.user_sample_pct <= 100"
    bad = [f for f in d.text_fields if f not in TEXT_FIELDS]
    assert d.text_fields and not bad, f"data.text_fields {bad} not allowed; use a subset of {TEXT_FIELDS}"
    assert all(f in d.max_chars for f in d.text_fields), "data.max_chars needs an entry for every text field"
    assert p.max_seq_len >= 2 and 0 <= p.cold_frac < 1 and 0 <= p.val_cold_frac < 1 and p.cold_frac + p.val_cold_frac < 1, "protocol fractions invalid"
    assert p.split in ("s1", "s2", "s3", "s4") and 0 < p.val_quantile < p.test_quantile < 1 and p.future_window >= 1, "protocol.split s1 | s2 | s3 | s4; 0 < val_quantile < test_quantile < 1; future_window >= 1"
    s = p.segments
    assert s.mode in ("mass", "count"), f"protocol.segments.mode={s.mode!r} (mass | count)"
    assert 0 < s.few_max < s.tail_max < s.mid_max, "protocol.segments must satisfy 0 < few_max < tail_max < mid_max"
    assert 0 < s.head_mass and 0 < s.mid_mass and s.head_mass + s.mid_mass < 1, "protocol.segments: 0 < head_mass, 0 < mid_mass, head_mass + mid_mass < 1"
    assert e.max_seq_length > 0 and e.batch_size > 0, "embed.max_seq_length / batch_size must be positive"
    assert m.encoder in ("sasrec", "gru"), f"model.encoder={m.encoder!r}"
    assert m.seq_input in ("id_text", "id", "text"), f"model.seq_input={m.seq_input!r}"
    assert m.gate in ("content", "count", "user", "rule", "fixed", "equal", "stack", "rrf", "poe", "hard"), f"model.gate={m.gate!r}"
    assert t.scheme in ("joint", "staged"), f"train.scheme={t.scheme!r}"
    assert t.scheme == "joint" or cfg.family in ("afhe", "acc"), f"train.scheme: staged is defined for the families afhe and acc, not {cfg.family!r}"
    assert t.scheme == "staged" or m.gate not in ("stack", "rrf", "poe", "hard"), "model.gate stack / rrf / poe / hard need train.scheme: staged"
    assert t.scheme == "joint" or t.loss == "full", "train.scheme: staged trains every expert with the full softmax (set train.loss: full)"
    assert m.item_repr in ("shrinkage", "hard", "id") and m.graph in ("leakfree", "standard"), f"model.item_repr={m.item_repr!r} / model.graph={m.graph!r}"
    assert m.seq_score in ("dot", "cosine") and m.item_bias in ("none", "free", "count") and m.concat_op in ("cat", "mean"), "model.seq_score / item_bias / concat_op invalid"
    assert 0 in cfg.eval.gammas, "eval.gammas must contain 0 (the unaugmented model)"
    for v, names in cfg.eval.adjust.items():
        assert v in ("p", "c", "b"), f"eval.adjust.{v}: views are p, c, b"
    assert m.cold_history in ("content", "drop", "unknown") and cfg.fuse.user_summary in ("state", "text"), "model.cold_history / fuse.user_summary invalid"
    assert t.loss in ("full", "sampled", "bpr", "bce") and 0 <= t.label_smoothing < 1, f"train.loss={t.loss!r} (full | sampled | bpr | bce); 0 <= label_smoothing < 1"
    assert cfg.fuse.cv_epochs >= 1 and cfg.fuse.checkpoint_every >= 0 and cfg.fuse.cv_examples >= 0, "fuse.cv_epochs >= 1, fuse.checkpoint_every >= 0, fuse.cv_examples >= 0"
    assert t.select in ("ndcg", "recall", "mrr"), f"train.select={t.select!r}"
    assert t.select_k >= 1 and not (t.logq and t.loss != "sampled"), "train.select_k >= 1; train.logq needs train.loss: sampled"
    assert 0 <= m.expert_dropout < 1, "model.expert_dropout in [0, 1)"
    assert cfg.data.source in ("amazon", "csv") and (cfg.data.source == "amazon" or (cfg.data.csv.interactions and cfg.data.csv.items)), "data.source amazon | csv (csv needs data.csv.interactions and data.csv.items)"
    assert t.gen_weight >= 0 and m.tail_threshold >= 1 and m.n_adaptors >= 1, "train.gen_weight >= 0, model.tail_threshold >= 1, model.n_adaptors >= 1"
    assert 0 < t.user_frac <= 1, "train.user_frac in (0, 1]"
    assert m.d_t >= 1 and 0 < m.message_frac < 1 and m.kappa0 > 0, "model.d_t >= 1, 0 < message_frac < 1, kappa0 > 0"
    assert m.fusion in ("score", "representation", "probability"), f"model.fusion={m.fusion!r}"
    assert m.branches and set(m.branches) <= {SEMANTIC, SEQUENTIAL, COLLABORATIVE}, f"model.branches={m.branches!r} must be a subset of L, M, G"
    assert 0 <= m.weight_floor < 1 / len(m.branches), "model.weight_floor must be in [0, 1/#branches)"
    assert m.d_f % m.sasrec.heads == 0, "model.d_f must be divisible by model.sasrec.heads"
    assert t.epochs >= 1 and t.batch_size >= 1 and 0 <= t.neg_uniform_mix <= 1, "train.epochs / batch_size / neg_uniform_mix invalid"
    assert all(0 <= t[k] < 1 for k in ("p_cold", "p_hist", "edge_dropout")), "train.p_cold / p_hist / edge_dropout must be in [0,1)"
    assert cfg.compute.device in ("auto", "cpu", "cuda") and cfg.compute.accum_steps >= 1, "compute.device / accum_steps invalid"
    assert cfg.tune.trials >= 1 and cfg.eval.batch_users >= 1, "tune.trials / eval.batch_users must be >= 1"
    assert cfg.eval.ks and cfg.stats.bootstrap >= 100 and 0 < cfg.stats.alpha < 1 and cfg.stats.delta_rel > 0, "eval / stats settings invalid"


def fingerprint(cfg, *sections, extra=None):
    """Short hash of the given config sections (+ seed + extra); decides whether a stage is up to date."""
    blob = json.dumps({"cfg": {s: cfg[s] for s in sections}, "seed": cfg["seed"], "extra": extra}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out
