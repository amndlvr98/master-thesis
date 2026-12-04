"""Item text construction from raw metadata fields + embedding file naming. Everything is driven by config plm.*:
text_fields (order matters), max_chars (per-field cap, 'default' + overrides), labels, prefix, name, max_seq_length, normalize."""
import hashlib, json, os, re
import numpy as np

FIELDS = ["title", "categories", "store", "main_category", "features", "description", "details"]


def _clean(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(s))).strip()


def _join(v):
    if v is None:
        return ""
    if isinstance(v, dict):
        v = [f"{k}: {x}" for k, x in v.items() if x not in (None, "")]
    if isinstance(v, (list, tuple)):
        v = " ".join(_clean(x) for x in v if x)
    return _clean(v)


def extract(d):
    """Raw meta record (Amazon 2023 or 2018 keys) -> cleaned strings for every field in FIELDS."""
    c = d.get("categories") or d.get("category") or []
    if isinstance(c, list) and c and isinstance(c[0], list):
        c = c[0]
    return {"title": _join(d.get("title")), "categories": " > ".join(map(str, c)) if isinstance(c, list) else _join(c),
            "store": _join(d.get("store") or d.get("brand")), "main_category": _join(d.get("main_category")),
            "features": _join(d.get("features") or d.get("feature")), "description": _join(d.get("description")),
            "details": _join(d.get("details"))}


def build_text(meta, plm):
    mc, out = plm["max_chars"], []
    for f in plm["text_fields"]:
        v = (meta.get(f) or "")[: mc.get(f, mc["default"])]
        if v:
            out.append(f"{f}: {v}" if plm["labels"] else v)
    return plm["prefix"] + (" | ".join(out) if out else "unknown item")


def emb_tag(plm):
    if plm.get("tag"):
        return plm["tag"]
    key = [plm["name"], plm["text_fields"], plm["max_chars"], plm["labels"], plm["prefix"], plm["max_seq_length"], plm["normalize"]]
    h = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:6]
    return f"{re.sub(r'[^A-Za-z0-9.]+', '-', plm['name'].split('/')[-1]).strip('-')}_{'+'.join(plm['text_fields'])}_{h}"


def emb_path(cfg):
    return os.path.join(cfg["paths"]["proc"], f"sem_{emb_tag(cfg['plm'])}.npy")


def emb_info(cfg):
    p = emb_path(cfg)[:-4] + ".json"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def load_sem(cfg):
    p = emb_path(cfg)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} not found. Create it with: python -m src.data.embed [--profile P] "
                                f"[--set plm.name=... \"plm.text_fields=[title,description]\"] or --variants <variant>")
    return np.load(p)
