"""STAGE 3  EMBED  (thesis 7.3)
Frozen text embeddings of every item (a sentence-transformer, or the offline 'hash' encoder for tests) + token counts (text-quality
feature q_i). Stored as a blob in table `embeddings` (row 0 = padding zeros); `items.n_tokens` is filled."""
import hashlib, json, re, time, zlib
import numpy as np
from .compute import pick_device
from .config import fingerprint
from .db import from_blob, to_blob

STAGE = "embed"


def embedding_tag(cfg):
    e = cfg.embed
    key = json.dumps([e.model, e.max_seq_length, e.normalize, e.prefix, e.hash_dim, cfg.data.text_fields, cfg.data.max_chars], sort_keys=True)
    return f"{re.sub(r'[^A-Za-z0-9.]+', '-', e.model.split('/')[-1]).strip('-')}-{hashlib.sha1(key.encode()).hexdigest()[:6]}"


def _hash_encoder(cfg):
    """Offline signed feature-hashing encoder: no download, deterministic (used by selftest and as a no-network fallback)."""
    dim = cfg.embed.hash_dim
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())

    def encode(texts):
        out = np.zeros((len(texts), dim), np.float32)
        for r, t in enumerate(texts):
            for w in tok(t):
                h = zlib.crc32(w.encode())
                out[r, h % dim] += 1.0 if (h >> 16) & 1 else -1.0
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return encode, lambda texts: [len(tok(t)) for t in texts], dim, cfg.embed.max_seq_length


def _st_encoder(cfg, device):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(cfg.embed.model, device=device)
    try:
        limit = m[0].auto_model.config.max_position_embeddings - 2
    except Exception:
        limit = 512
    m.max_seq_length = min(cfg.embed.max_seq_length, limit)
    m.tokenizer.model_max_length = 10 ** 6  # we only count tokens here
    encode = lambda texts: m.encode(texts, batch_size=cfg.embed.batch_size, show_progress_bar=True, convert_to_numpy=True,
                                    normalize_embeddings=cfg.embed.normalize).astype(np.float32)
    return encode, lambda texts: [len(x) for x in m.tokenizer(texts, add_special_tokens=True)["input_ids"]], (getattr(m, 'get_embedding_dimension', None) or m.get_sentence_embedding_dimension)(), int(m.max_seq_length)


def load_embeddings(db, cfg):
    r = db.one("SELECT data FROM embeddings WHERE tag=?", (embedding_tag(cfg),))
    if r is None:
        raise FileNotFoundError("no embeddings for this configuration; run:  python -m afhe embed")
    return from_blob(r["data"])


def run(cfg, db, log, force=False):
    p = db.stage_get("protocol")
    assert p and p["status"] == "done", "run stage 2 first:  python -m afhe protocol"
    rows = db.all("SELECT item, text FROM items ORDER BY item")
    items_hash = hashlib.sha1("|".join(r["text"] for r in rows).encode()).hexdigest()[:10]
    tag = embedding_tag(cfg)
    h = fingerprint(cfg, "embed", "data", extra=items_hash)
    if not force and db.stage_done(STAGE, h) and db.scalar("SELECT COUNT(*) FROM embeddings WHERE tag=?", (tag,)):
        return log.info("up to date, skipped (--force to redo)")
    t0, texts = time.time(), [cfg.embed.prefix + r["text"] for r in rows]
    if cfg.embed.model == "hash":
        encode, tokens, dim, max_len = _hash_encoder(cfg)
    else:
        encode, tokens, dim, max_len = _st_encoder(cfg, pick_device(cfg, log))
    with log.step(f"encode {len(texts):,} item texts ({cfg.embed.model}, dim {dim})"):
        emb = encode(texts)
    n_tok = np.array(tokens(texts))
    arr = np.zeros((len(texts) + 1, emb.shape[1]), np.float32)
    arr[1:] = emb
    info = {"tag": tag, "model": cfg.embed.model, "dim": int(dim), "max_seq_length": max_len, "tokens_mean": round(float(n_tok.mean()), 1),
            "tokens_p95": int(np.percentile(n_tok, 95)), "truncated_pct": round(100 * float((n_tok > max_len).mean()), 1), "example": texts[0][:200]}
    with db.tx():
        db.run("INSERT OR REPLACE INTO embeddings(tag, model, dim, items_hash, created, info, data) VALUES (?,?,?,?,?,?,?)",
               (tag, cfg.embed.model, int(dim), items_hash, time.strftime("%Y-%m-%d %H:%M:%S"), json.dumps(info), to_blob(arr)))
        db.many("UPDATE items SET n_tokens=? WHERE item=?", [(int(n), k + 1) for k, n in enumerate(n_tok)])
    db.stage_finish(STAGE, h, time.time() - t0, info)
    log.info(f"{info['model']} dim={dim} | tokens mean {info['tokens_mean']} p95 {info['tokens_p95']} | truncated {info['truncated_pct']}%")
