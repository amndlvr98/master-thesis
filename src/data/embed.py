"""Frozen sentence-transformer embeddings of item text -> <proc>/sem_<tag>.npy ([n_items+1, dim], row 0 = padding zeros)
+ sem_<tag>.json (model, fields, limits, token/truncation stats, examples). Text and model come from config plm.*; the file name
encodes them (tag), so several text/model choices live side by side and ablation variants pick theirs automatically.
python -m src.data.embed [--profile P] [--set plm.name=... "plm.text_fields=[title,description]"] [--variants afhe_text_rich afhe_plm_mpnet] [--force]"""
import argparse, hashlib, json, os, time
import numpy as np, pandas as pd
from src.config import add_args, load_cfg, setup_hw
from src.data.text import build_text, emb_info, emb_path, emb_tag
from src.log import log, setup, step


def embed_one(cfg, dev, bs, force=False):
    P, M = cfg["paths"], cfg["plm"]
    out = emb_path(cfg)
    items = pd.read_csv(os.path.join(P["proc"], "items.csv")).sort_values("i")
    items_id = hashlib.sha1(",".join(items.asin.astype(str)).encode()).hexdigest()[:8]  # fingerprint of the item set
    if os.path.exists(out) and not force:
        if (emb_info(cfg) or {}).get("items_id") == items_id:
            log(f"embedding exists and matches the current items, skip: {out}")
            return out
        log(f"embedding file is STALE (items changed since it was made) -> re-computing: {out}")
    mp = os.path.join(P["proc"], "items_meta.jsonl")
    if os.path.exists(mp):
        meta = {}
        with open(mp, encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                meta[r["i"]] = r
        texts = [build_text(meta.get(int(i), {}), M) for i in items.i]
    else:
        log("WARNING: items_meta.jsonl missing (re-run preprocess) -> using items.csv text, plm.text_fields ignored")
        texts = items.text.fillna("unknown item").tolist()
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    with step(f"load sentence-transformer {M['name']}"):
        model = SentenceTransformer(M["name"], device=dev)
        try:
            lim = model[0].auto_model.config.max_position_embeddings - 2
        except Exception:
            lim = 512
        model.max_seq_length = min(M["max_seq_length"], lim)
    dim = model.get_sentence_embedding_dimension()
    model.tokenizer.model_max_length = 10 ** 6  # silence length warnings; we only count tokens here
    with step("text statistics"):
        lens = np.array([len(x) for x in model.tokenizer(texts, add_special_tokens=True)["input_ids"]])
        empty = sum(1 for x in texts if x[len(M["prefix"]):] == "unknown item")
        stats = {"empty_text_pct": 100 * empty / len(texts), "mean_chars": float(np.mean([len(x) for x in texts])),
                 "mean_tokens": float(lens.mean()), "p95_tokens": float(np.percentile(lens, 95)),
                 "truncated_pct": float(100 * (lens > model.max_seq_length).mean())}
        log(f"  fields={M['text_fields']} dim={dim} max_seq_length={model.max_seq_length} | " + ", ".join(f"{k}={v:.1f}" for k, v in stats.items()))
        log(f"  example text: {texts[0][:300]!r}")
    with step(f"encode {len(texts):,} texts (batch {bs})"):
        emb = model.encode(texts, batch_size=bs, show_progress_bar=True, convert_to_numpy=True,
                           normalize_embeddings=M["normalize"]).astype(np.float32)
    arr = np.zeros((len(items) + 1, emb.shape[1]), dtype=np.float32)
    arr[items.i.values] = emb
    np.save(out, arr)
    info = {"items_id": items_id, "tag": emb_tag(M), "model": M["name"], "dim": int(dim), "text_fields": M["text_fields"], "max_chars": M["max_chars"],
            "labels": M["labels"], "prefix": M["prefix"], "max_seq_length": int(model.max_seq_length), "normalize": M["normalize"],
            "n_items": len(items), **stats, "device": dev, "seconds": round(time.time() - t0, 1),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "examples": [t[:300] for t in texts[:3]]}
    json.dump(info, open(out[:-4] + ".json", "w", encoding="utf-8"), indent=1)
    log(f"DONE saved {out} {arr.shape}")
    return out


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--variants", nargs="*", default=[], help="embed for these ablation variants (their plm.* settings)")
    ap.add_argument("--bs", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg0 = load_cfg(a.config, a.profile, None, a.set)
    setup("embed", cfg0)
    dev = setup_hw(cfg0)
    for v in (a.variants or [None]):
        cfg = load_cfg(a.config, a.profile, v, a.set)
        log(f"embedding for variant={v} tag={emb_tag(cfg['plm'])}")
        embed_one(cfg, dev, a.bs or cfg["plm"]["batch_size"], a.force)


if __name__ == "__main__":
    main()
