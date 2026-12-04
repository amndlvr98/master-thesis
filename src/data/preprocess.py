"""Preprocess Amazon Reviews (2023 or 2018 keys) -> data/proc/{interactions,items}.csv
Raw files (put in paths.raw): <category>.jsonl and meta_<category>.jsonl (.gz ok).
2023 data: HF dataset McAuley-Lab/Amazon-Reviews-2023 (review_categories/, meta_categories/).
Run: python -m src.data.preprocess [--debug]
"""
import argparse, contextlib, gzip, io, json, os, zlib
from tqdm import tqdm
from src.data.text import FIELDS, build_text, extract
from src.log import log, setup, step
from src.config import add_args, from_args
import pandas as pd, yaml


def _lines(path, desc):  # line iterator with a byte-based progress bar (+ETA); works for .gz too
    raw = open(path, "rb")
    stream = gzip.GzipFile(fileobj=raw) if path.lower().endswith(".gz") else raw
    bar = tqdm(total=os.path.getsize(path), unit="B", unit_scale=True, desc=desc, mininterval=2)
    try:
        for n, l in enumerate(io.TextIOWrapper(stream, encoding="utf-8")):
            if n % 20000 == 0:
                bar.update(raw.tell() - bar.n)
            yield l
    finally:
        bar.update(max(raw.tell() - bar.n, 0))
        bar.close()
        raw.close()


@contextlib.contextmanager
def _open(path, desc=""):
    g = _lines(path, desc)
    try:
        yield g
    finally:
        g.close()


def _find(raw, cat, meta):
    fs = os.listdir(raw)
    c = [f for f in fs if cat.lower() in f.lower() and ".json" in f.lower()
         and f.lower().startswith("meta") == meta]
    if not c:
        raise FileNotFoundError(f"No {'meta' if meta else 'review'} file for '{cat}' in {os.path.abspath(raw)}; found: {fs}")
    return os.path.join(raw, sorted(c, key=len)[0])


def _first(d, *ks):
    for k in ks:
        if d.get(k) not in (None, "", []):
            return d[k]
    return None


def _quick_user(l):  # cheap user-id peek so skipped users are not JSON-parsed
    for key in ('"user_id": "', '"reviewerID": "'):
        i = l.find(key)
        if i >= 0:
            j = i + len(key)
            return l[j:l.find('"', j)]
    return None


def read_reviews(path, max_lines=None, pct=100):
    rows = []
    with _open(path, "reviews") as f:
        for n, l in enumerate(f):
            if max_lines and n >= max_lines:
                break
            if pct < 100:
                qu = _quick_user(l)
                if qu is not None and zlib.crc32(qu.encode()) % 100 >= pct:
                    continue
            d = json.loads(l)
            u = _first(d, "user_id", "reviewerID")
            if pct < 100 and zlib.crc32(str(u).encode()) % 100 >= pct:
                continue
            rows.append((u, _first(d, "parent_asin", "asin"), _first(d, "timestamp", "unixReviewTime")))
    return pd.DataFrame(rows, columns=["u", "i", "ts"]).dropna().drop_duplicates(["u", "i"])


def kcore(df, k):
    while True:
        n = len(df)
        df = df[df.groupby("u").u.transform("size") >= k]
        df = df[df.groupby("i").i.transform("size") >= k]
        if len(df) == n:
            return df


def item_text(d):
    t = _first(d, "title") or ""
    c = _first(d, "categories", "category") or []
    if isinstance(c, list):
        if c and isinstance(c[0], list):
            c = c[0]
        c = " > ".join(map(str, c))
    b = _first(d, "store", "brand") or ""
    return " | ".join(x for x in (str(t), str(c), str(b)) if x)


def read_meta(path, keep):
    out = {}
    with _open(path, "meta") as f:
        for l in f:
            d = json.loads(l)
            a = _first(d, "parent_asin", "asin")
            if a in keep:
                out[a] = extract(d)
    return out


def shrink_users(raw, k, max_users, seed, log=print):
    """Largest user subset whose k-core has <= max_users users. Searches over the NUMBER of raw users (random order) and
    re-applies the k-core each try, because sampling users AFTER the k-core makes items fall below k and collapses the data."""
    users = raw.u.drop_duplicates().sample(frac=1.0, random_state=seed).values
    lo, hi, best, best_n = 0, len(users), None, -1
    for _ in range(12):
        mid = (lo + hi) // 2
        sub = kcore(raw[raw.u.isin(users[:mid])], k)
        n = sub.u.nunique()
        log(f"  try {mid:,} raw users -> {n:,} users, {sub.i.nunique():,} items after k-core")
        if n <= max_users:
            lo = mid
            if n > best_n:
                best, best_n = sub, n
        else:
            hi = mid
    return best


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--no_cache", action="store_true", help="re-read the raw review file instead of the cached user sample")
    a = ap.parse_args()
    cfg = from_args(a)
    setup("preprocess" + ("-debug" if a.debug else ""), cfg)
    P, D = cfg["paths"], cfg["data"]
    max_lines, max_users, pct = (200000, 2000, 100) if a.debug else (D.get("max_lines"), D.get("max_users"), D.get("user_sample_pct", 100))
    cat, k = D["category"], D["kcore"]
    log(f"profile={cfg['profile']} out={P['proc']} user_sample_pct={pct} max_users={max_users} kcore={k} max_lines={max_lines}")
    rf, mf = _find(P["raw"], cat, False), _find(P["raw"], cat, True)
    log(f"review file: {rf} | meta file: {mf}")
    cache = os.path.join(os.path.dirname(os.path.normpath(P["raw"])), "cache", f"{cat}_p{pct}_l{max_lines}.csv.gz")
    with step("read reviews (hash-sampled users)"):
        if os.path.exists(cache) and not a.no_cache:
            raw = pd.read_csv(cache, dtype={"u": str, "i": str})
            log(f"  loaded cached sample: {cache} (use --no_cache to re-read the raw file)")
        else:
            raw = read_reviews(rf, max_lines, pct)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            raw.to_csv(cache, index=False)
        log(f"  rows: {len(raw):,} | users: {raw.u.nunique():,} | items: {raw.i.nunique():,}")
    with step(f"{k}-core filter"):
        df = kcore(raw, k)
        log(f"  after k-core: users {df.u.nunique():,} | items {df.i.nunique():,} | interactions {len(df):,}")
    if max_users and df.u.nunique() > max_users:
        with step(f"shrink to <= {max_users:,} users (search over raw-user count, k-core on every try)"):
            df = shrink_users(raw, k, max_users, cfg["seed"], log)
            log(f"  kept users {df.u.nunique():,} | items {df.i.nunique():,} | interactions {len(df):,}")
    elif max_users:
        log(f"WARNING: only {df.u.nunique():,} users < max_users={max_users:,}; raise data.user_sample_pct for more")
    assert len(df) > 0, "no data left after filtering: raise data.user_sample_pct (and/or max_users)"
    with step("remap ids + sort by time"):
        df["u"] = df.u.factorize()[0] + 1  # 0 reserved for padding
        codes, asins = df.i.factorize()
        df["i"] = codes + 1
        df = df.sort_values(["u", "ts"])
    with step("read item metadata"):
        meta = read_meta(mf, set(asins))
        items = pd.DataFrame({"i": range(1, len(asins) + 1), "asin": asins})
        items["text"] = [build_text(meta.get(a, {}), cfg["plm"]) for a in asins]
        log("  field coverage: " + ", ".join(f"{f} {100 * sum(1 for a in asins if meta.get(a, {}).get(f)) / max(len(asins), 1):.0f}%" for f in FIELDS))
    with step("write csv"):
        os.makedirs(P["proc"], exist_ok=True)
        df.to_csv(os.path.join(P["proc"], "interactions.csv"), index=False)
        items.to_csv(os.path.join(P["proc"], "items.csv"), index=False)
        with open(os.path.join(P["proc"], "items_meta.jsonl"), "w", encoding="utf-8") as fo:  # raw fields -> any text_fields choice later
            for i, a in zip(items.i, items.asin):
                fo.write(json.dumps({"i": int(i), "asin": a, **{f: v[:2000] for f, v in meta.get(a, {}).items()}}) + "\n")
    log(f"DONE users={df.u.nunique()} items={len(items)} inter={len(df)} avg_seq={len(df) / df.u.nunique():.1f} "
        f"no_meta={sum(a not in meta for a in asins)}")

if __name__ == "__main__":
    main()
