"""STAGE 1  DATA  (thesis 6.1, 6.5)
Raw Amazon reviews + item metadata -> hash-sampled users -> k-core -> items with a text template -> database tables
`users`, `items`, `interactions`. Only title, brand, category path and description enter the item text."""
import contextlib, gzip, io, json, os, re, time, zlib
import numpy as np
import pandas as pd
from .config import TEXT_FIELDS, fingerprint

STAGE = "data"


# ---------------------------------------------------------------- raw file reading
def find_file(raw_dir, category, meta):
    names = os.listdir(raw_dir) if os.path.isdir(raw_dir) else []
    hit = [n for n in names if category.lower() in n.lower() and ".json" in n.lower() and n.lower().startswith("meta") == meta]
    if not hit:
        raise FileNotFoundError(f"no {'metadata' if meta else 'review'} file for '{category}' in {os.path.abspath(raw_dir)} (found: {names})")
    return os.path.join(raw_dir, sorted(hit, key=len)[0])


class _NoBar:
    n = 0

    def update(self, k):
        self.n += k

    def close(self):
        pass


def _lines(path, desc):
    """Line iterator over .json/.jsonl/.gz with a byte-based progress bar."""
    raw = open(path, "rb")
    stream = gzip.GzipFile(fileobj=raw) if path.lower().endswith(".gz") else raw
    try:
        from tqdm import tqdm
        bar = tqdm(total=os.path.getsize(path), unit="B", unit_scale=True, desc=desc, mininterval=2, leave=False)
    except ImportError:
        bar = _NoBar()
    try:
        for n, line in enumerate(io.TextIOWrapper(stream, encoding="utf-8")):
            if n % 20000 == 0:
                bar.update(raw.tell() - bar.n)
            yield line
    finally:
        bar.close()
        raw.close()


def _peek_user(line):  # cheap user-id lookup so skipped users are not JSON-parsed
    for key in ('"user_id": "', '"reviewerID": "'):
        i = line.find(key)
        if i >= 0:
            j = i + len(key)
            return line[j:line.find('"', j)]
    return None


def read_reviews(path, pct, max_lines):
    rows = []
    with contextlib.closing(_lines(path, "reviews")) as lines:
        for n, line in enumerate(lines):
            if max_lines and n >= max_lines:
                break
            if pct < 100:
                u = _peek_user(line)
                if u is not None and zlib.crc32(u.encode()) % 100 >= pct:
                    continue
            d = json.loads(line)
            u, i, t = d.get("user_id") or d.get("reviewerID"), d.get("parent_asin") or d.get("asin"), d.get("timestamp") or d.get("unixReviewTime")
            if u is None or i is None or t is None or (pct < 100 and zlib.crc32(str(u).encode()) % 100 >= pct):
                continue
            rows.append((u, i, int(t)))
    return pd.DataFrame(rows, columns=["u", "i", "ts"]).drop_duplicates(["u", "i"])


def _clean(x):
    if isinstance(x, dict):
        x = [f"{k}: {v}" for k, v in x.items()]
    if isinstance(x, (list, tuple)):
        x = " ".join(str(v) for v in x if v)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(x or ""))).strip()


def extract_fields(d):
    """Metadata record (Amazon 2023 or 2018 keys) -> the four allowed text fields."""
    c = d.get("categories") or d.get("category") or []
    if c and isinstance(c, list) and isinstance(c[0], list):
        c = c[0]
    return {"title": _clean(d.get("title")), "brand": _clean(d.get("store") or d.get("brand")),
            "categories": " > ".join(map(str, c)) if isinstance(c, list) else _clean(c), "description": _clean(d.get("description"))}


def read_meta(path, keep):
    out = {}
    with contextlib.closing(_lines(path, "metadata")) as lines:
        for line in lines:
            d = json.loads(line)
            a = d.get("parent_asin") or d.get("asin")
            if a in keep:
                out[a] = extract_fields(d)
    return out


def build_text(fields, data_cfg):
    """Fixed item-text template: the allowed fields in configured order, each capped, joined by ' | '."""
    parts = [fields.get(f, "")[: data_cfg.max_chars[f]] for f in data_cfg.text_fields]
    return " | ".join(p for p in parts if p) or "unknown item"


# ---------------------------------------------------------------- filtering
def kcore(df, k):
    while True:
        n = len(df)
        df = df[df.groupby("u").u.transform("size") >= k]
        df = df[df.groupby("i").i.transform("size") >= k]
        if len(df) == n:
            return df


def shrink_users(raw, k, max_users, seed):
    """Largest random user subset whose k-core has <= max_users users. Searches over the number of RAW users and re-applies the
    k-core on every try (sampling after the k-core would push items below k and collapse the data)."""
    users = raw.u.drop_duplicates().sample(frac=1.0, random_state=seed).values
    lo, hi, best, best_n = 0, len(users), None, -1
    for _ in range(12):
        mid = (lo + hi) // 2
        sub = kcore(raw[raw.u.isin(users[:mid])], k)
        n = sub.u.nunique()
        if n <= max_users:
            lo = mid
            if n > best_n:
                best, best_n = sub, n
        else:
            hi = mid
    return best


def _counts(df):
    return {"users": int(df.u.nunique()), "items": int(df.i.nunique()), "interactions": int(len(df))}


def _sample(cfg, path, log):
    """Hash-sampled raw reviews, cached on disk (the raw file is large and slow to read)."""
    d = cfg.data
    cache = os.path.join(cfg.paths.cache, f"{d.category}_p{d.user_sample_pct}_l{d.max_lines}_{os.path.getsize(path)}.csv.gz")
    if os.path.exists(cache):
        log.info(f"using cached user sample ({os.path.basename(cache)})")
        return pd.read_csv(cache, dtype={"u": str, "i": str})
    with log.step(f"read reviews (user_sample_pct={d.user_sample_pct})"):
        raw = read_reviews(path, d.user_sample_pct, d.max_lines)
    os.makedirs(cfg.paths.cache, exist_ok=True)
    raw.to_csv(cache, index=False)
    return raw


# ---------------------------------------------------------------- stage entry point
def run(cfg, db, log, force=False):
    d = cfg.data
    rf, mf = find_file(cfg.paths.raw, d.category, False), find_file(cfg.paths.raw, d.category, True)
    h = fingerprint(cfg, "data", extra=[(os.path.basename(p), os.path.getsize(p)) for p in (rf, mf)])
    if not force and db.stage_done(STAGE, h):
        return log.info("up to date, skipped (--force to redo)")
    t0 = time.time()
    raw = _sample(cfg, rf, log)
    info = {"reviews_file": os.path.basename(rf), "meta_file": os.path.basename(mf), "sampled": _counts(raw)}
    df = kcore(raw, d.kcore)
    info["after_kcore"] = _counts(df)
    if d.max_users and df.u.nunique() > d.max_users:
        df = shrink_users(raw, d.kcore, d.max_users, cfg.seed)
    elif d.max_users:
        log.warn(f"only {df.u.nunique():,} users available (< data.max_users={d.max_users:,}); raise data.user_sample_pct for more")
    assert df is not None and len(df) > 0, "no data left after filtering: raise data.user_sample_pct (or lower data.kcore)"
    ucodes, raw_users = df.u.factorize()
    df = df.assign(u=ucodes + 1)
    codes, asins = df.i.factorize()
    df = df.assign(i=codes + 1).sort_values(["u", "ts"])
    with log.step("read item metadata"):
        meta = read_meta(mf, set(asins))
    fields = [meta.get(a, dict.fromkeys(TEXT_FIELDS, "")) for a in asins]
    texts = [build_text(f, d) for f in fields]
    with db.tx():
        for t in ("interactions", "items", "users", "embeddings"):
            db.run(f"DELETE FROM {t}")
        db.many("INSERT INTO items(item, asin, title, brand, categories, description, text) VALUES (?,?,?,?,?,?,?)",
                [(k + 1, a, f["title"], f["brand"], f["categories"], f["description"], t) for k, (a, f, t) in enumerate(zip(asins, fields, texts))])
        db.many("INSERT INTO users(user, raw_id) VALUES (?,?)", [(k + 1, str(r)) for k, r in enumerate(raw_users)])
        db.many("INSERT INTO interactions(user, item, ts) VALUES (?,?,?)", df[["u", "i", "ts"]].values.tolist())
    n_chars = np.array([len(t) for t in texts])
    info["final"] = {**_counts(df), "avg_per_user": round(len(df) / df.u.nunique(), 2), "avg_per_item": round(len(df) / df.i.nunique(), 2),
                     "density_pct": round(100 * len(df) / (df.u.nunique() * df.i.nunique()), 4)}
    info["text"] = {"coverage_pct": {f: round(100 * float(np.mean([bool(x[f]) for x in fields])), 1) for f in TEXT_FIELDS},
                    "chars_mean": round(float(n_chars.mean()), 1), "chars_p95": int(np.percentile(n_chars, 95)), "fields": list(d.text_fields)}
    db.stage_finish(STAGE, h, time.time() - t0, info)
    f = info["final"]
    log.info(f"users={f['users']:,} items={f['items']:,} interactions={f['interactions']:,} | avg/user {f['avg_per_user']} avg/item {f['avg_per_item']} "
             f"density {f['density_pct']}% | text coverage {info['text']['coverage_pct']}")
