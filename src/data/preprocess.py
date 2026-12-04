"""Preprocess Amazon Reviews (2023 or 2018 keys) -> data/proc/{interactions,items}.csv
Raw files (put in paths.raw): <category>.jsonl and meta_<category>.jsonl (.gz ok).
2023 data: HF dataset McAuley-Lab/Amazon-Reviews-2023 (review_categories/, meta_categories/).
Run: python -m src.data.preprocess [--debug]
"""
import argparse, gzip, json, os, zlib
from src.config import add_args, from_args
import pandas as pd, yaml


def _open(p):
    if p.lower().endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, encoding="utf-8")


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
    with _open(path) as f:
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
    with _open(path) as f:
        for l in f:
            d = json.loads(l)
            a = _first(d, "parent_asin", "asin")
            if a in keep:
                out[a] = item_text(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    cfg = from_args(a)
    P, D = cfg["paths"], cfg["data"]
    max_lines, max_users, pct = (200000, 2000, 100) if a.debug else (D.get("max_lines"), D.get("max_users"), D.get("user_sample_pct", 100))
    cat = D["category"]
    df = kcore(read_reviews(_find(P["raw"], cat, False), max_lines, pct), D["kcore"])
    if max_users and df.u.nunique() > max_users:
        keep = df.u.drop_duplicates().sample(max_users, random_state=cfg["seed"])
        df = kcore(df[df.u.isin(keep)], D["kcore"])
    df["u"] = df.u.factorize()[0] + 1  # 0 reserved for padding
    codes, asins = df.i.factorize()
    df["i"] = codes + 1
    df = df.sort_values(["u", "ts"])
    meta = read_meta(_find(P["raw"], cat, True), set(asins))
    items = pd.DataFrame({"i": range(1, len(asins) + 1), "asin": asins})
    items["text"] = items.asin.map(meta).fillna("unknown item")
    os.makedirs(P["proc"], exist_ok=True)
    df.to_csv(os.path.join(P["proc"], "interactions.csv"), index=False)
    items.to_csv(os.path.join(P["proc"], "items.csv"), index=False)
    print(f"users={df.u.nunique()} items={len(items)} inter={len(df)} "
          f"no_meta={int((items.text == 'unknown item').sum())}")


if __name__ == "__main__":
    main()
